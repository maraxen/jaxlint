"""JL023 per-iteration host sync on a device value (info; ``src/`` paths by default).

A host-side ``for``/``while`` body that forces a device value to the host on every
iteration (``.item()``, ``float(x)``, ``np.asarray(x)``, ``block_until_ready``, ...) serialises
the device against Python once per trip. The sensor is AST-only and flow-insensitive within
a scope: a name is device-tainted when any assignment in the same scope binds it to a device
expression. Loops whose body reads a wall clock (``time.perf_counter``, ``timeit``) are benchmark
loops, where a sync is intentional, and are skipped.

Two transfers cannot move out of their loop and are not reported: one whose value the loop needs
on the host, and a chunk written out to bound device memory (stored into a slice, or appended in a
``range(start, stop, step)`` loop). The loop needs a value that decides a ``while``, or an ``if``
that leaves the loop or picks a value it goes on to use, or whose ``int`` indexes, bounds a
``range`` or seeds ``random.Random``. Only the innermost loop counts, and the value has to be the
transfer's own result, not something computed from it by another call. Elements read from an array that the loop does not change
are still reported: the whole array can be transferred once.
"""

from __future__ import annotations

import ast
from collections import Counter
from collections.abc import Iterator
from pathlib import Path

from jaxlint.core.diagnostic import Diagnostic, Severity
from jaxlint.core.sensors._jax_names import (
    KERNEL_FAMILY,
    alias_map,
    is_kernel_decorator,
    jitted_name_table,
    resolve_dotted,
)

RULE_ID = "JL023"

_SYNC_METHODS = frozenset({"item", "tolist", "block_until_ready"})
_SCALAR_CASTS = frozenset({"float", "int", "bool"})
_NUMPY_SYNCS = {"numpy.asarray": "np.asarray()", "numpy.array": "np.array()"}
_JAX_SYNCS = {
    "jax.device_get": "jax.device_get()",
    "jax.block_until_ready": "jax.block_until_ready()",
}
# jax.* calls that return host values, shapes, dtypes or callables, not device arrays.
_JAX_NON_DEVICE = KERNEL_FAMILY | frozenset(
    {
        "jax.device_get",
        "jax.devices",
        "jax.local_devices",
        "jax.device_count",
        "jax.local_device_count",
        "jax.process_index",
        "jax.process_count",
        "jax.eval_shape",
        "jax.numpy.shape",
        "jax.numpy.ndim",
        "jax.numpy.size",
        "jax.numpy.dtype",
        "jax.numpy.result_type",
        "jax.numpy.issubdtype",
        "jax.numpy.finfo",
        "jax.numpy.iinfo",
    }
)
# Attributes of a device array that are host metadata, not device values.
_METADATA_ATTRS = frozenset({"shape", "ndim", "dtype", "size"})
_TIMING_CALLS = frozenset({"time.perf_counter", "time.perf_counter_ns", "time.time"})
_SCOPE_BARRIERS = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)
_LOOPS = (ast.For, ast.AsyncFor, ast.While)


def host_sync_diagnostics(
    tree: ast.Module, path: Path, *, everywhere: bool = False
) -> list[Diagnostic]:
    """JL023 diagnostics for ``tree``; outside ``src/`` paths only when ``everywhere`` is set."""
    if not everywhere and "src" not in path.parts:
        return []
    aliases = alias_map(tree)
    jit_table = jitted_name_table(tree, aliases)
    out: list[Diagnostic] = []
    for body in _host_scope_bodies(tree, aliases):
        out.extend(_scope_diagnostics(body, path, aliases, jit_table))
    return out


def _host_scope_bodies(tree: ast.Module, aliases: dict[str, str]) -> list[list[ast.stmt]]:
    """Statement lists of the module and of every function that is not a kernel or inside one."""
    bodies: list[list[ast.stmt]] = [tree.body]

    def visit(node: ast.AST) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if any(is_kernel_decorator(d, aliases) for d in child.decorator_list):
                    continue
                bodies.append(child.body)
            visit(child)

    visit(tree)
    return bodies


def _scope_walk(stmts: list[ast.stmt]) -> Iterator[ast.AST]:
    """Yield every node under ``stmts`` without descending into nested scopes."""
    # The barrier applies to the starting statements too: a module body must not walk
    # into its top-level functions, which are scanned as scopes of their own.
    stack: list[ast.AST] = [s for s in stmts if not isinstance(s, _SCOPE_BARRIERS)]
    while stack:
        node = stack.pop()
        yield node
        for child in ast.iter_child_nodes(node):
            if not isinstance(child, _SCOPE_BARRIERS):
                stack.append(child)


def _targets(statement: ast.AST) -> list[ast.expr]:
    if isinstance(statement, ast.Assign):
        return statement.targets
    if isinstance(statement, (ast.AnnAssign, ast.AugAssign, ast.NamedExpr)):
        return [statement.target]
    return []


def _names(node: ast.AST, context: type[ast.expr_context]) -> Iterator[str]:
    for n in ast.walk(node):
        if isinstance(n, ast.Name) and isinstance(n.ctx, context):
            yield n.id


def _flows_to(
    call: ast.Call, parents: dict[int, ast.AST]
) -> tuple[ast.AST, ast.If | ast.While | None, set[str]]:
    """Follow the value of ``call`` up through operators and scalar casts.

    Returns the node it ends in, the ``if`` or ``while`` it is a test of, and the names it is
    bound to. A value handed to any other call is no longer the transfer's own result.
    """
    node: ast.AST = call
    while (parent := parents.get(id(node))) is not None:
        if isinstance(parent, (ast.If, ast.While)) and node is parent.test:
            return node, parent, set()
        if isinstance(parent, (ast.Assign, ast.AnnAssign, ast.AugAssign, ast.NamedExpr)):
            targets = _targets(parent)
            # ``a, b = float(x), float(y)``: each name gets its own element.
            if isinstance(node, ast.Tuple) or not isinstance(parent.value, ast.Tuple):
                return node, None, {n for t in targets for n in _names(t, ast.Store)}
        if isinstance(parent, ast.Tuple) and isinstance(up := parents.get(id(parent)), ast.Assign):
            bound: set[str] = set()
            for target in up.targets:
                if isinstance(target, ast.Tuple) and len(target.elts) == len(parent.elts):
                    at = next(k for k, e in enumerate(parent.elts) if e is node)
                    bound |= set(_names(target.elts[at], ast.Store))
            return node, None, bound
        cast = (
            isinstance(parent, ast.Call)
            and isinstance(parent.func, ast.Name)
            and parent.func.id in _SCALAR_CASTS
        )
        if not (cast or isinstance(parent, (ast.BinOp, ast.BoolOp, ast.UnaryOp, ast.Compare))):
            break
        node = parent
    return node, None, set()


class _Loop:
    """What the innermost loop around a transfer does with values; built once per loop."""

    def __init__(self, loop: ast.stmt, parents: dict[int, ast.AST], aliases: dict[str, str]):
        self.loop = loop
        self.parents = parents
        nodes = list(_scope_walk([loop]))
        self.stored = {
            n.id for n in nodes if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)
        }
        self.reads = Counter(_names(loop, ast.Load))
        self.tests: dict[str, list[ast.If | ast.While]] = {}
        self.index_exprs: list[ast.AST] = []
        for node in nodes:
            if isinstance(node, (ast.If, ast.While)):
                for name in set(_names(node.test, ast.Load)):
                    self.tests.setdefault(name, []).append(node)
            elif isinstance(node, ast.Subscript):
                self.index_exprs.append(node.slice)
            elif isinstance(node, ast.Call):
                ranged = isinstance(node.func, ast.Name) and node.func.id == "range"
                if ranged or resolve_dotted(node.func, aliases) == "random.Random":
                    self.index_exprs.extend(node.args)
        self.indices = {id(n) for e in self.index_exprs for n in ast.walk(e)}
        self.index_names = {n for e in self.index_exprs for n in _names(e, ast.Load)}
        self._decides: dict[int, bool] = {}

    def decides(self, node: ast.If | ast.While) -> bool:
        """True when the test ends the loop or picks a value that the loop goes on to use."""
        if isinstance(node, ast.While):
            return True
        if id(node) not in self._decides:
            inside = [n for st in [*node.body, *node.orelse] for n in _scope_walk([st])]
            own = Counter(n for st in [*node.body, *node.orelse] for n in _names(st, ast.Load))
            self._decides[id(node)] = any(
                isinstance(n, (ast.Break, ast.Return, ast.Raise))
                or (
                    isinstance(n, ast.Name)
                    and isinstance(n.ctx, ast.Store)
                    and self.reads[n.id] > own[n.id]  # read outside the branches
                )
                for n in inside
            )
        return self._decides[id(node)]

    def needs_on_host(self, call: ast.Call) -> bool:
        """True when the loop cannot go on without this value on the host."""
        element = call.func.value if isinstance(call.func, ast.Attribute) else None
        if any(self._is_fixed_element(a) for a in [element, *call.args]):
            return False
        node, test, names = _flows_to(call, self.parents)
        if test is not None:
            return self.decides(test)
        if any(
            t.lineno >= call.lineno or isinstance(t, ast.While)
            for name in names
            for t in self.tests.get(name, [])
            if self.decides(t)
        ):
            return True
        is_int = isinstance(call.func, ast.Name) and call.func.id == "int"
        return is_int and (id(node) in self.indices or bool(names & self.index_names))

    def _is_fixed_element(self, expr: ast.AST | None) -> bool:
        """True for ``edges[i]`` or ``self.perm[i]`` where the loop leaves the array alone."""
        if not isinstance(expr, ast.Subscript):
            return False
        base = expr.value
        while isinstance(base, (ast.Attribute, ast.Subscript)):
            base = base.value
        return isinstance(base, ast.Name) and base.id not in self.stored

    def writes_a_chunk(self, call: ast.Call) -> bool:
        """True for an array copy into ``out[start:end]``, or appended in a stepped loop."""
        if isinstance(call.func, ast.Name) and call.func.id in _SCALAR_CASTS:
            return False
        if isinstance(call.func, ast.Attribute) and call.func.attr == "item":
            return False
        node: ast.AST = call
        while (parent := self.parents.get(id(node))) is not None and not isinstance(node, ast.stmt):
            if isinstance(parent, ast.Call) and isinstance(parent.func, ast.Attribute):
                if parent.func.attr == "append" and _is_stepped(self.loop):
                    return True
            node = parent
        return any(
            isinstance(part, ast.Slice) and (part.lower is not None or part.upper is not None)
            for target in _targets(node)
            for sub in ast.walk(target)
            if isinstance(sub, ast.Subscript)
            for part in ast.walk(sub.slice)
        )


def _is_stepped(loop: ast.AST) -> bool:
    """True for ``for i in range(start, stop, step)`` with a step that skips ahead."""
    if not isinstance(loop, ast.For) or not isinstance(loop.iter, ast.Call):
        return False
    func, args = loop.iter.func, loop.iter.args
    if not (isinstance(func, ast.Name) and func.id == "range" and len(args) == 3):
        return False
    step = args[2]
    if isinstance(step, ast.UnaryOp):
        return False
    return not (isinstance(step, ast.Constant) and step.value == 1)


def _scope_diagnostics(
    body: list[ast.stmt], path: Path, aliases: dict[str, str], jit_table: dict[str, str]
) -> list[Diagnostic]:
    tainted = _device_names(body, aliases, jit_table)
    out: list[Diagnostic] = []
    seen: set[int] = set()
    parents = {id(c): n for s in body for n in ast.walk(s) for c in ast.iter_child_nodes(n)}
    contexts: dict[int, _Loop] = {}
    for loop in (n for n in _scope_walk(body) if isinstance(n, _LOOPS)):
        loop_nodes = list(_scope_walk(loop.body))
        if _times_the_loop(loop_nodes, aliases):
            continue
        for call in (n for n in loop_nodes if isinstance(n, ast.Call)):
            if id(call) in seen:
                continue
            hit = _sync_call(call, tainted, aliases, jit_table)
            if hit is None:
                continue
            seen.add(id(call))
            inner: ast.AST = call
            while not isinstance(inner, _LOOPS):
                inner = parents[id(inner)]
            assert isinstance(inner, ast.stmt)
            if id(inner) not in contexts:
                contexts[id(inner)] = _Loop(inner, parents, aliases)
            context = contexts[id(inner)]
            if context.writes_a_chunk(call) or context.needs_on_host(call):
                continue
            op, name = hit
            msg = (
                f"`{op}` on device value `{name}` inside a loop forces a host sync every "
                "iteration; keep values on device across the loop and transfer once."
            )
            out.append(Diagnostic(RULE_ID, Severity.INFO, msg, path, call.lineno, call.col_offset))
    return out


def _times_the_loop(nodes: list[ast.AST], aliases: dict[str, str]) -> bool:
    for node in nodes:
        if isinstance(node, ast.Call):
            head = resolve_dotted(node.func, aliases)
            if head and (head in _TIMING_CALLS or head.startswith("timeit.")):
                return True
    return False


def _device_names(
    body: list[ast.stmt], aliases: dict[str, str], jit_table: dict[str, str]
) -> set[str]:
    """Names bound in this scope to a device expression (fixpoint over assignments)."""
    assigns = [
        n for n in _scope_walk(body) if isinstance(n, (ast.Assign, ast.AnnAssign, ast.AugAssign))
    ]
    assigns.sort(key=lambda n: n.lineno)
    tainted: set[str] = set()
    changed = True
    while changed:
        before = len(tainted)
        for node in assigns:
            value = node.value
            if value is None:
                continue
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                _taint_target(target, value, tainted, aliases, jit_table)
        changed = len(tainted) != before
    return tainted


def _taint_target(
    target: ast.expr,
    value: ast.expr,
    tainted: set[str],
    aliases: dict[str, str],
    jit_table: dict[str, str],
) -> None:
    if isinstance(target, ast.Name):
        if _is_device(value, tainted, aliases, jit_table):
            tainted.add(target.id)
        return
    if isinstance(target, (ast.Tuple, ast.List)):
        if isinstance(value, (ast.Tuple, ast.List)) and len(value.elts) == len(target.elts):
            for t, v in zip(target.elts, value.elts, strict=True):
                _taint_target(t, v, tainted, aliases, jit_table)
        elif _is_device(value, tainted, aliases, jit_table):
            # Only plain names: ``self.a, self.b = step(x)`` says nothing about ``self``.
            for elt in target.elts:
                inner = elt.value if isinstance(elt, ast.Starred) else elt
                _taint_target(inner, value, tainted, aliases, jit_table)


def _is_device(
    expr: ast.expr, tainted: set[str], aliases: dict[str, str], jit_table: dict[str, str]
) -> bool:
    if isinstance(expr, ast.Name):
        return expr.id in tainted
    if isinstance(expr, ast.Subscript):
        return _is_device(expr.value, tainted, aliases, jit_table)
    if isinstance(expr, ast.Attribute):
        return expr.attr not in _METADATA_ATTRS and _is_device(
            expr.value, tainted, aliases, jit_table
        )
    if isinstance(expr, ast.Call):
        head = resolve_dotted(expr.func, aliases)
        if head is None:
            return False
        if head in jit_table:
            return True
        if head.startswith("jax.") and head not in _JAX_NON_DEVICE:
            return True
    return False


def _sync_call(
    call: ast.Call, tainted: set[str], aliases: dict[str, str], jit_table: dict[str, str]
) -> tuple[str, str] | None:
    """Return ``(op, value-name)`` when ``call`` forces a device value to the host."""
    func = call.func
    if isinstance(func, ast.Attribute) and func.attr in _SYNC_METHODS:
        if _is_device(func.value, tainted, aliases, jit_table):
            return f".{func.attr}()", _describe(func.value)
    if isinstance(func, ast.Name) and func.id in _SCALAR_CASTS and len(call.args) == 1:
        arg = call.args[0]
        if _is_device(arg, tainted, aliases, jit_table):
            return f"{func.id}()", _describe(arg)
        return None
    head = resolve_dotted(func, aliases)
    op = _NUMPY_SYNCS.get(head or "") or _JAX_SYNCS.get(head or "")
    if op is not None and call.args and _is_device(call.args[0], tainted, aliases, jit_table):
        return op, _describe(call.args[0])
    return None


def _describe(expr: ast.expr) -> str:
    node = expr
    while isinstance(node, (ast.Subscript, ast.Attribute)):
        node = node.value
    if isinstance(node, ast.Name):
        return node.id
    text = ast.unparse(expr)
    return text if len(text) <= 40 else text[:37] + "..."
