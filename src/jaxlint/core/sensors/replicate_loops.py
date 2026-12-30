"""JL021: host-side loop over replicates, restarts or PRNG keys whose axis should be batched.

The name rule flags a host ``for`` loop whose iterable carries a replicate identifier. Three
signals add recall for loops the name rule misses (one diagnostic per loop, severity INFO):

- S1 restarts: the name rule's places hold an identifier such as ``n_init`` or ``n_restarts``;
- S2 iterating keys: the iterable is a split-derived name or an inline ``jax.random.split(...)``,
  directly or as an argument of ``enumerate``/``zip``;
- S3 indexing keys: ``range(...)`` with a single-name target ``i`` and ``K[i]`` in a call argument,
  where ``K`` is split-derived, or a ``keys``-like parameter in a module that imports JAX.

Guards: a loop that carries state (an iteration reads a name before setting it, and the body sets
that name; advancing a key with ``split`` or ``fold_in`` does not count) is skipped, for the name
rule only when a call computes from that value; S2 and S3 do not apply inside ``__init__`` or ``__post_init__``. The name rule also skips loops that read a stopwatch
and names that count spatial copies (``n_reps_per_dim``). Loops inside a JIT/GRAD kernel are skipped.
"""

from __future__ import annotations

import ast
import re
from collections.abc import Iterator
from pathlib import Path
from typing import NamedTuple

from jaxlint.core.diagnostic import Diagnostic, Severity
from jaxlint.core.sensors._jax_names import alias_map, is_kernel_decorator, resolve_dotted

_REPLICATE_RE = re.compile(
    r"boot|resampl|replicat|n_?perm|permutation|n_?draw|n_?rep\b|n_?reps"
    r"|n_?trial|n_?seed|n_?sample",
    re.IGNORECASE,
)
# Copies of a box along an axis, such as ``n_reps_per_dim``: tiles, not replicates.
_SPATIAL_RE = re.compile(r"rep(?:s|licas?|licates?)?_per_(?:dim|axis|side)", re.IGNORECASE)
_COLLECTING: frozenset[str] = frozenset(
    {"append", "concat", "concatenate", "stack", "hstack", "vstack", "column_stack"}
    | {"maximum", "minimum", "add", "logaddexp"}
)
_STOPWATCH: frozenset[str] = frozenset({"time.perf_counter", "time.perf_counter_ns"})
_RESTART_RE = re.compile(r"(?:^|_)n_?(inits?|restarts?)$", re.IGNORECASE)
_KEY_PARAM_RE = re.compile(r"(?:sub)?keys|\w*_keys")  # matched with fullmatch
_SPLIT = "jax.random.split"
_KEY_OPS: frozenset[str] = frozenset({_SPLIT, "jax.random.fold_in"})
_CONSTRUCTORS: frozenset[str] = frozenset({"__init__", "__post_init__"})
_SCOPE_NODES: tuple[type[ast.AST], ...] = (
    ast.FunctionDef,
    ast.AsyncFunctionDef,
    ast.ClassDef,
    ast.Lambda,
)
_BindStmt = ast.Assign | ast.AnnAssign | ast.AugAssign
_TRIVIAL_NAMES: frozenset[str] = frozenset(
    {
        "print",
        "len",
        "range",
        "str",
        "format",
        "tqdm",
        "float",
        "int",
        "bool",
        "tuple",
        "list",
        "dict",
        "set",
        "zip",
        "enumerate",
        "isinstance",
        "sorted",
        "min",
        "max",
        "abs",
        "sum",
    }
)
_TRIVIAL_ATTRS: frozenset[str] = frozenset({"append", "extend", "format"})
_TRIVIAL_CHAIN_ROOTS: frozenset[str] = frozenset({"logging", "logger", "time", "tqdm"})


def replicate_loop_diagnostics(tree: ast.Module, path: Path) -> list[Diagnostic]:
    visitor = ReplicateLoopSensor(path)
    visitor.visit(tree)
    return visitor.diagnostics


class _Binding(NamedTuple):
    """One assignment of ``name`` at ``pos``; ``split`` when it binds a split-derived value."""

    pos: tuple[int, int]
    name: str
    split: bool


class _Scope(NamedTuple):
    """Bindings in one function (or module) body, and that function's parameter names."""

    bindings: tuple[_Binding, ...]
    params: frozenset[str]

    def last_split(self, name: str, pos: tuple[int, int]) -> bool | None:
        """Split status of the last binding of ``name`` above ``pos``; None when unbound."""
        found: bool | None = None
        for binding in self.bindings:
            if binding.pos >= pos:
                break
            if binding.name == name:
                found = binding.split
        return found


class _Flag(NamedTuple):
    name: str  # named in the message and used by the nested-duplicate check
    keyed: bool  # key-axis message (S2/S3) rather than the replicate-axis message
    signal: bool  # matched S1-S3 rather than the name rule


class ReplicateLoopSensor(ast.NodeVisitor):
    def __init__(self, path: Path):
        self.path = path
        self.diagnostics: list[Diagnostic] = []
        self.aliases: dict[str, str] = {}
        self._kernel_depth = 0
        self._scopes: list[_Scope] = [_Scope((), frozenset())]
        self._functions: list[str] = []
        self._jax_imported = False
        # Name-rule flags and S1-S3 flags keep separate nesting stacks, so a signal flag never
        # suppresses a loop the name rule flagged before.
        self._replicate_flags: list[str] = []
        self._signal_flags: list[str] = []

    def visit_Module(self, node: ast.Module) -> None:
        self.aliases = alias_map(node)
        self._jax_imported = any(t == "jax" or t.startswith("jax.") for t in self.aliases.values())
        self._scopes = [_scope_of(node, self.aliases)]
        self.generic_visit(node)

    def _visit_function(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        is_kernel = any(is_kernel_decorator(d, self.aliases) for d in node.decorator_list)
        self._kernel_depth += int(is_kernel)
        self._scopes.append(_scope_of(node, self.aliases))
        self._functions.append(node.name)
        self.generic_visit(node)
        self._functions.pop()
        self._scopes.pop()
        self._kernel_depth -= int(is_kernel)

    visit_FunctionDef = _visit_function
    visit_AsyncFunctionDef = _visit_function

    def visit_For(self, node: ast.For) -> None:
        flag = self._flag_for(node) if self._kernel_depth == 0 else None
        stack: list[str] | None = None
        if flag is not None:
            call = _first_nontrivial_call(node.body)
            if call is not None and _accumulates(node.body):
                self.diagnostics.append(
                    Diagnostic("JL021", Severity.INFO, _message(flag, call), self.path, node.lineno)
                )
                stack = self._signal_flags if flag.signal else self._replicate_flags
                stack.append(flag.name)
        self.generic_visit(node)
        if stack is not None:
            stack.pop()

    def _flag_for(self, loop: ast.For) -> _Flag | None:
        """The flag for ``loop``: the name rule first, then S1-S3; None when not flagged."""
        name = _replicate_name(loop.iter, _REPLICATE_RE)
        if name is not None:
            skip = (
                name in self._replicate_flags
                or _SPATIAL_RE.search(name) is not None
                or _is_benchmark(loop, self.aliases)
                or _is_chain(loop, self.aliases)
            )
            return None if skip else _Flag(name, False, False)
        flag = self._signal_flag(loop)
        if flag is None or flag.name in self._replicate_flags or flag.name in self._signal_flags:
            return None
        return flag

    def _signal_flag(self, loop: ast.For) -> _Flag | None:
        if _carries_state(loop, self.aliases):
            return None
        restart = _replicate_name(loop.iter, _RESTART_RE)
        if restart is not None:
            return _Flag(restart, False, True)
        if any(f in _CONSTRUCTORS for f in self._functions):
            return None
        source = self._iterated_keys(loop) or self._indexed_keys(loop)
        return None if source is None else _Flag(source, True, True)

    def _iterated_keys(self, loop: ast.For) -> str | None:
        """S2: the loop iterates a split-derived name or inline split, maybe via zip/enumerate."""
        operands: list[ast.expr] = [loop.iter]
        iterable = loop.iter
        if (
            isinstance(iterable, ast.Call)
            and isinstance(iterable.func, ast.Name)
            and iterable.func.id in ("enumerate", "zip")
        ):
            operands = list(iterable.args)
        for expr in operands:
            found = self._key_operand(expr, loop)
            if found is not None:
                return found
        return None

    def _key_operand(self, expr: ast.expr, loop: ast.For) -> str | None:
        if isinstance(expr, ast.Call) and resolve_dotted(expr.func, self.aliases) == _SPLIT:
            return _SPLIT
        if isinstance(expr, ast.Name) and self._scopes[-1].last_split(expr.id, _pos(loop)) is True:
            return expr.id
        return None

    def _indexed_keys(self, loop: ast.For) -> str | None:
        """S3: a key array ``K`` with ``K[i]`` in a call argument of a ``range`` loop over ``i``."""
        iterable = loop.iter
        is_range = (
            isinstance(iterable, ast.Call)
            and isinstance(iterable.func, ast.Name)
            and iterable.func.id == "range"
        )
        if not is_range or not isinstance(loop.target, ast.Name):
            return None
        for name in _indexed_names(loop.body, loop.target.id):
            if self._is_key_array(name, loop):
                return name
        return None

    def _is_key_array(self, name: str, loop: ast.For) -> bool:
        scope = self._scopes[-1]
        last = scope.last_split(name, _pos(loop))
        if last is not None:
            return last
        return (
            self._jax_imported
            and name in scope.params
            and _KEY_PARAM_RE.fullmatch(name) is not None
        )


def _is_benchmark(loop: ast.For, aliases: dict[str, str]) -> bool:
    """True when the body reads a stopwatch: batching would change what is being timed."""
    heads = (resolve_dotted(n.func, aliases) for n in ast.walk(loop) if isinstance(n, ast.Call))
    return any(h is not None and (h in _STOPWATCH or h.startswith("timeit.")) for h in heads)


def _identifier_matches(expr: ast.expr, pattern: re.Pattern[str]) -> str | None:
    """Return the first Name/Attribute identifier under ``expr`` matching ``pattern``."""
    for node in ast.walk(expr):
        if isinstance(node, ast.Name):
            ident = node.id
        elif isinstance(node, ast.Attribute):
            ident = node.attr
        else:
            continue
        if pattern.search(ident):
            return ident
    return None


def _replicate_name(iterable: ast.expr, pattern: re.Pattern[str]) -> str | None:
    """Matching identifier when ``iterable`` is ``range(..)``, ``enumerate(..)`` or a bare name."""
    if isinstance(iterable, ast.Call):
        func = iterable.func
        if isinstance(func, ast.Name) and func.id == "range" and iterable.args:
            return _identifier_matches(iterable.args[-1], pattern)
        if isinstance(func, ast.Name) and func.id == "enumerate" and iterable.args:
            return _replicate_name(iterable.args[0], pattern)
        return None
    if isinstance(iterable, (ast.Name, ast.Attribute)):
        return _identifier_matches(iterable, pattern)
    return None


def _chain_parts(expr: ast.expr) -> list[str]:
    parts: list[str] = []
    node: ast.expr = expr
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
    return parts


def _is_trivial_callee(func: ast.expr) -> bool:
    parts = _chain_parts(func)
    if not parts:
        return False
    if len(parts) == 1:
        return parts[0] in _TRIVIAL_NAMES
    if parts[0] in _TRIVIAL_ATTRS:
        return True
    return any(p in _TRIVIAL_CHAIN_ROOTS for p in parts)


def _first_nontrivial_call(body: list[ast.stmt]) -> ast.Call | None:
    for stmt in body:
        for node in ast.walk(stmt):
            if isinstance(node, ast.Call) and not _is_trivial_callee(node.func):
                return node
    return None


def _accumulates(body: list[ast.stmt]) -> bool:
    """True when the body appends/extends, augments with a call result, or subscript-assigns."""
    for stmt in body:
        for node in ast.walk(stmt):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr in ("append", "extend")
            ):
                return True
            if isinstance(node, ast.AugAssign) and any(
                isinstance(n, ast.Call) for n in ast.walk(node.value)
            ):
                return True
            if isinstance(node, (ast.Assign, ast.AugAssign, ast.AnnAssign)):
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                if any(isinstance(n, ast.Subscript) for t in targets for n in ast.walk(t)):
                    return True
    return False


def _pos(node: ast.stmt) -> tuple[int, int]:
    return (node.lineno, node.col_offset)


def _message(flag: _Flag, call: ast.Call) -> str:
    callee = ast.unparse(call.func)[:60]
    if flag.keyed:
        return (
            f"Host loop over keys from {flag.name} calls {callee} per iteration; "
            "batch the key axis (jax.vmap) and measure with `xtrax profile`."
        )
    return (
        f"Host loop over {flag.name} replicates calls {callee} per iteration; "
        "batch the replicate axis (jax.vmap / batched NumPy) and measure "
        "with `xtrax profile`."
    )


def _assignments(node: ast.AST) -> Iterator[_BindStmt]:
    """Assign/AnnAssign/AugAssign statements under ``node``, skipping nested defs and classes."""
    for child in ast.iter_child_nodes(node):
        if isinstance(child, _SCOPE_NODES):
            continue
        if isinstance(child, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            yield child
        yield from _assignments(child)


def _bound(target: ast.expr, split: bool) -> list[tuple[str, bool]]:
    """Names bound by ``target``; only a bare or starred name of a split call counts as split."""
    if isinstance(target, ast.Name):
        return [(target.id, split)]
    if isinstance(target, ast.Starred):
        return _bound(target.value, split)
    if isinstance(target, (ast.Tuple, ast.List)):
        out: list[tuple[str, bool]] = []
        for elt in target.elts:
            out.extend(_bound(elt, split and isinstance(elt, ast.Starred)))
        return out
    return []


def _is_split_call(value: ast.expr, aliases: dict[str, str]) -> bool:
    return isinstance(value, ast.Call) and resolve_dotted(value.func, aliases) == _SPLIT


def _scope_of(
    node: ast.Module | ast.FunctionDef | ast.AsyncFunctionDef, aliases: dict[str, str]
) -> _Scope:
    """Bindings in ``node``'s own body (nested defs excluded) and its parameter names."""
    bindings: list[_Binding] = []
    for stmt in _assignments(node):
        if stmt.value is None:
            continue
        is_plain = isinstance(stmt, (ast.Assign, ast.AnnAssign))
        split = is_plain and _is_split_call(stmt.value, aliases)
        targets = stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target]
        for target in targets:
            for name, is_split in _bound(target, split):
                bindings.append(_Binding(_pos(stmt), name, is_split))
    params: frozenset[str] = frozenset()
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        args = node.args
        params = frozenset(a.arg for a in (*args.posonlyargs, *args.args, *args.kwonlyargs))
    return _Scope(tuple(sorted(bindings)), params)


def _loaded(expr: ast.AST, aliases: dict[str, str]) -> set[str]:
    """Names and dotted attributes that ``expr`` reads.

    Arguments of ``split`` and ``fold_in`` are left out (advancing a key is not carried state), and
    so are names bound inside ``expr`` by a lambda or comprehension.
    """
    if isinstance(expr, ast.Call) and resolve_dotted(expr.func, aliases) in _KEY_OPS:
        return set()
    loads: set[str] = set()
    for child in ast.iter_child_nodes(expr):
        loads |= _loaded(child, aliases)
    if isinstance(expr, ast.Lambda):
        loads -= {n.arg for n in ast.walk(expr.args) if isinstance(n, ast.arg)}
    elif isinstance(expr, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
        for gen in expr.generators:
            loads -= _stored(gen.target)
    elif isinstance(expr, ast.Name) and isinstance(expr.ctx, ast.Load):
        loads.add(expr.id)
    elif isinstance(expr, ast.Attribute) and isinstance(expr.ctx, ast.Load):
        loads.add(ast.unparse(expr))
    return loads


def _is_set(name: str, defined: set[str]) -> bool:
    """True when ``name`` or an object it is an attribute of is in ``defined``."""
    parts = name.split(".")
    return any(".".join(parts[: i + 1]) in defined for i in range(len(parts)))


def _stored(target: ast.expr) -> set[str]:
    """Names and dotted attributes that ``target`` binds; subscript stores bind nothing."""
    if isinstance(target, (ast.Tuple, ast.List)):
        return {name for elt in target.elts for name in _stored(elt)}
    if isinstance(target, ast.Starred):
        return _stored(target.value)
    if isinstance(target, (ast.Name, ast.Attribute)):
        return {ast.unparse(target)}
    return set()


class _IterationReads:
    """Names one loop iteration reads before setting them, and names it sets at all."""

    def __init__(self, aliases: dict[str, str]):
        self.aliases = aliases
        self.early: set[str] = set()
        self.bound: set[str] = set()

    def _read(self, expr: ast.AST | None, defined: set[str]) -> None:
        if expr is not None:
            loads = _loaded(expr, self.aliases)
            self.early |= {name for name in loads if not _is_set(name, defined)}

    def _bind(self, target: ast.expr, defined: set[str]) -> None:
        names = _stored(target)
        self.bound |= names
        defined |= names

    def block(self, stmts: list[ast.stmt], defined: set[str]) -> None:
        """Walk ``stmts`` in order; ``defined`` gains the names that are certainly set."""
        for stmt in stmts:
            self._statement(stmt, defined)

    def _statement(self, stmt: ast.stmt, defined: set[str]) -> None:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            defined.add(stmt.name)
        elif isinstance(stmt, (ast.Assign, ast.AnnAssign)):
            self._read(stmt.value, defined)
            if stmt.value is not None:
                for target in stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target]:
                    self._bind(target, defined)
        elif isinstance(stmt, ast.AugAssign):
            # ``total += v`` alone is a reduction; it carries only if ``total`` is read elsewhere.
            self._read(stmt.value, defined)
            self.bound |= _stored(stmt.target)
        elif isinstance(stmt, ast.If):
            # ``if loss < best: best = loss`` picks among independent runs; a test that can end
            # the loop depends on earlier iterations.
            if _can_exit(stmt):
                self._read(stmt.test, defined)
            then, other = set(defined), set(defined)
            self.block(stmt.body, then)
            self.block(stmt.orelse, other)
            if _terminates(stmt.body):
                defined |= other
            elif _terminates(stmt.orelse):
                defined |= then
            else:
                defined |= then & other
        elif isinstance(stmt, (ast.For, ast.AsyncFor)):
            self._read(stmt.iter, defined)
            inner = set(defined)
            self._bind(stmt.target, inner)
            self.block(stmt.body, inner)
            defined |= inner  # assume the nested loop runs at least once
            self.block(stmt.orelse, defined)
        elif isinstance(stmt, ast.While):
            self._read(stmt.test, defined)
            self.block(stmt.body, defined)
            self.block(stmt.orelse, defined)
        elif isinstance(stmt, (ast.With, ast.AsyncWith)):
            for item in stmt.items:
                self._read(item.context_expr, defined)
                if item.optional_vars is not None:
                    self._bind(item.optional_vars, defined)
            self.block(stmt.body, defined)
        elif isinstance(stmt, (ast.Try, ast.TryStar)):
            before = set(defined)
            self.block(stmt.body, defined)
            for handler in stmt.handlers:
                self.block(handler.body, set(before))
            self.block(stmt.orelse, defined)
            self.block(stmt.finalbody, defined)
        elif isinstance(stmt, ast.Match):
            self._read(stmt.subject, defined)
            for case in stmt.cases:
                self.block(case.body, set(defined))
        else:
            self._read(stmt, defined)


def _terminates(block: list[ast.stmt]) -> bool:
    """True when control never runs past the end of ``block``."""
    return bool(block) and isinstance(block[-1], (ast.Continue, ast.Break, ast.Return, ast.Raise))


def _chains_through_array(body: list[ast.stmt]) -> bool:
    """True when the body stores ``a[i]`` and reads ``a`` at an index it does not store."""
    stores: set[tuple[str, str]] = set()
    loads: set[tuple[str, str]] = set()
    for stmt in body:
        for node in ast.walk(stmt):
            if isinstance(node, ast.Subscript):
                found = loads if isinstance(node.ctx, ast.Load) else stores
                found.add((ast.unparse(node.value), ast.unparse(node.slice)))
    arrays = {array for array, _ in stores}
    return any(array in arrays for array, _ in loads - stores)


def _can_exit(stmt: ast.If) -> bool:
    exits = (ast.Break, ast.Return, ast.Raise)
    return any(
        isinstance(n, exits)
        for branch in (stmt.body, stmt.orelse)
        for s in branch
        for n in ast.walk(s)
    )


def _carries_state(loop: ast.For, aliases: dict[str, str]) -> bool:
    """True when an iteration reads a value that an earlier iteration set."""
    reads = _IterationReads(aliases)
    reads.block(loop.body, _stored(loop.target))
    return bool(reads.early & reads.bound) or _chains_through_array(loop.body)


def _is_chain(loop: ast.For, aliases: dict[str, str]) -> bool:
    """True when an iteration computes from what an earlier one set, as in ``s = step(s)``.

    Narrower than :func:`_carries_state`: collecting results (``res = np.append(res, stat(x))``,
    ``best = max(best, r)``, ``count = count + 1``) leaves the iterations independent.
    """
    reads = _IterationReads(aliases)
    reads.block(loop.body, _stored(loop.target))
    carried = reads.early & reads.bound
    for call in (n for stmt in loop.body for n in ast.walk(stmt) if isinstance(n, ast.Call)):
        parts = _chain_parts(call.func)
        if _is_trivial_callee(call.func) or (parts and parts[0] in _COLLECTING):
            continue
        # Only the operands themselves: ``f(g(s))`` is judged at ``g``.
        operands = [*call.args, *(k.value for k in call.keywords)]
        if ".at[" not in ast.unparse(call.func):  # ``res.at[b].set(v)`` only stores ``v``
            operands.append(call.func)
        if any(carried & _loaded(operand, aliases) for operand in operands):
            return True
    return _chains_through_array(loop.body)


def _indexed_names(body: list[ast.stmt], index: str) -> list[str]:
    """Names ``K`` with ``K[index]`` inside a call argument (positional or keyword) in ``body``."""
    names: list[str] = []
    for stmt in body:
        for call in ast.walk(stmt):
            if not isinstance(call, ast.Call):
                continue
            for arg in [*call.args, *(kw.value for kw in call.keywords)]:
                for sub in ast.walk(arg):
                    if (
                        isinstance(sub, ast.Subscript)
                        and isinstance(sub.value, ast.Name)
                        and isinstance(sub.slice, ast.Name)
                        and sub.slice.id == index
                    ):
                        names.append(sub.value.id)
    return names
