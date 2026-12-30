"""Is a divisor guarded against zero? Used by JL012.

A guard is what an author writes to keep a divisor away from zero: ``x + eps``,
``jnp.maximum(x, 1.0)``, ``jnp.where(ok, x, 1.0)``. A name counts as guarded when every
assignment that can reach the division is guarded. Whatever is unclear is not guarded.
Nodes need a ``parent`` attribute.
"""

from __future__ import annotations

import ast
import re
from collections.abc import Callable
from typing import NamedTuple

from jaxlint.core.sensors._jax_names import alias_map, resolve_dotted

_EPS_RE = re.compile(r"(?:^|_)(?:eps|epsilon|tiny)\d*$", re.IGNORECASE)
_Function = ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda
_COMPREHENSIONS = (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)
_LOOPS = (ast.For, ast.AsyncFor, ast.While)
_CASTS = frozenset({"float", "asarray", "array", "float32", "float64", "bfloat16", "float16"})
_ZEROS = frozenset({"zeros", "zeros_like"})
_LARGER_OF = frozenset({"max", "jax.lax.max"})
_MAX_NAMES = 40  # names followed one after another; a longer chain counts as unclear


class _Binding(NamedTuple):
    pos: tuple[int, int]
    node: ast.AST  # the assignment statement, or the name when the value is unclear
    value: ast.expr | None


_Test = Callable[[ast.expr, int], bool]


class NonzeroChecker:
    """Answers :meth:`is_guarded` for the divisors of one module."""

    def __init__(self, tree: ast.Module) -> None:
        self._aliases = alias_map(tree)
        self._bindings: dict[int, dict[str, list[_Binding]]] = {}
        self._memo: dict[tuple[int, str], bool] = {}

    def is_guarded(self, node: ast.expr) -> bool:
        """True when ``node`` is a nonzero constant or carries a guard against zero."""
        return self._nonzero(node, 0)

    # What an expression says about itself. ``depth`` counts the names followed so far.

    def _positive(self, node: ast.expr, depth: int) -> bool:
        """A positive constant, ``pi``, or something named like an epsilon."""
        number = _number(node)
        if number is not None:
            return number > 0
        if isinstance(node, ast.Attribute):
            return node.attr == "pi" or _EPS_RE.search(node.attr) is not None
        if isinstance(node, ast.Name):
            if _EPS_RE.search(node.id):
                return not self._every_binding(node, self._not_positive, depth)
            return self._every_binding(node, self._positive, depth)
        return False

    @staticmethod
    def _not_positive(node: ast.expr, depth: int) -> bool:
        number = _number(node)
        return number is not None and number <= 0

    def _zero(self, node: ast.expr, depth: int) -> bool:
        if isinstance(node, ast.Call):
            return _last_name(node.func) in _ZEROS
        if isinstance(node, ast.Name):
            return self._every_binding(node, self._zero, depth)
        return _number(node) == 0

    def _nonzero(self, node: ast.expr, depth: int) -> bool:
        number = _number(node)
        if number is not None:
            return number != 0
        if isinstance(node, ast.UnaryOp):
            return isinstance(node.op, (ast.USub, ast.UAdd)) and self._nonzero(node.operand, depth)
        if isinstance(node, ast.BinOp):
            if isinstance(node.op, ast.Add):
                return self._positive(node.left, depth) or self._positive(node.right, depth)
            if isinstance(node.op, ast.Mult):
                return self._nonzero(node.left, depth) and self._nonzero(node.right, depth)
            return isinstance(node.op, (ast.Pow, ast.Div)) and self._nonzero(node.left, depth)
        if isinstance(node, ast.Call):
            return self._guarding_call(node, depth)
        if isinstance(node, ast.Name) and self._every_binding(node, self._nonzero, depth):
            return True
        return self._positive(node, depth)

    def _guarding_call(self, call: ast.Call, depth: int) -> bool:
        name, args = _last_name(call.func), call.args
        full = resolve_dotted(call.func, self._aliases) or ""
        if name == "maximum" or full in _LARGER_OF:
            return len(args) > 1 and any(self._positive(a, depth) for a in args)
        if name == "clip":
            # ``jnp.clip(x, low, high)`` or ``x.clip(low, high)``.
            first = 1 if full.startswith(("jax.", "numpy.", "jnp.", "np.")) else 0
            named = [k.value for k in call.keywords if k.arg in ("min", "a_min")]
            return any(self._positive(a, depth) for a in [*args[first : first + 1], *named])
        if name == "where" and len(args) == 3:
            arms = args[1:]
            return any(self._nonzero(a, depth) for a in arms) and not any(
                self._zero(a, depth) for a in arms
            )
        if name == "sqrt" or name in _CASTS:
            return bool(args) and self._nonzero(args[0], depth)
        return False

    # What the assignments of a name say about it.

    def _every_binding(self, name: ast.Name, test: _Test, depth: int) -> bool:
        """True when ``test`` holds for every assignment that can reach this use of ``name``."""
        if depth >= _MAX_NAMES:
            return False
        reaching = self._reaching(name)
        return bool(reaching) and all(self._binding_holds(b, test, depth + 1) for b in reaching)

    def _binding_holds(self, binding: _Binding, test: _Test, depth: int) -> bool:
        kind = getattr(test, "__name__", "")
        key = (id(binding.node), kind)
        if key not in self._memo:
            self._memo[key] = False  # the answer if the assignment depends on itself
            node = binding.node
            if isinstance(node, ast.AugAssign):
                holds = isinstance(node.op, ast.Add) and self._positive(node.value, depth)
                self._memo[key] = holds and kind in ("_nonzero", "_positive")
            else:
                self._memo[key] = binding.value is not None and test(binding.value, depth)
        return self._memo[key]

    def _reaching(self, name: ast.Name) -> list[_Binding]:
        """Assignments that can reach ``name``; empty when its value is unclear."""
        use: ast.AST = name
        inside = True
        while True:
            path, scope = _path_to_scope(use)
            if scope is None or _comprehension_binds(path, name.id):
                return []
            bindings = self._scope_bindings(scope).get(name.id, [])
            if isinstance(scope, ast.ClassDef) and not inside:
                bindings = []  # methods do not see class-level names
            is_parameter = isinstance(scope, _Function) and name.id in _parameters(scope)
            if bindings or is_parameter:
                return _select(path, bindings, is_parameter, called_later=not inside)
            use, inside = scope, False

    def _scope_bindings(self, scope: ast.AST) -> dict[str, list[_Binding]]:
        """Every binding directly in ``scope``, by name, in source order."""
        if id(scope) not in self._bindings:
            table: dict[str, list[_Binding]] = {}
            for node in _nodes_in_scope(scope):
                for name, binding in _bound_by(node):
                    table.setdefault(name, []).append(binding)
            for found in table.values():
                found.sort(key=lambda b: b.pos)
            self._bindings[id(scope)] = table
        return self._bindings[id(scope)]


def _number(node: ast.expr) -> float | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    return None


def _last_name(func: ast.expr) -> str | None:
    return func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", None)


def _parent(node: ast.AST) -> ast.AST | None:
    return getattr(node, "parent", None)


def _pos(node: ast.AST) -> tuple[int, int]:
    return getattr(node, "lineno", 0), getattr(node, "col_offset", 0)


def _runs_outside(child: ast.AST, scope: ast.AST) -> bool:
    """Defaults, decorators, annotations and base classes run in the scope around ``scope``."""
    if isinstance(scope, ast.Lambda):
        return child is not scope.body
    if isinstance(scope, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return child not in scope.body
    return False


def _path_to_scope(node: ast.AST) -> tuple[list[ast.AST], ast.AST | None]:
    """``node`` and its ancestors up to the scope it runs in, and that scope."""
    path = [node]
    curr = _parent(node)
    while curr is not None:
        scopes = (_Function, ast.ClassDef, ast.Module)
        if any(isinstance(curr, s) for s in scopes) and not _runs_outside(path[-1], curr):
            return path, curr
        path.append(curr)
        curr = _parent(curr)
    return path, None


def _nodes_in_scope(scope: ast.AST) -> list[ast.AST]:
    out: list[ast.AST] = []
    body = getattr(scope, "body", [])
    stack: list[ast.AST] = list(body) if isinstance(body, list) else [body]
    while stack:
        node = stack.pop()
        out.append(node)
        for child in ast.iter_child_nodes(node):
            opens_scope = isinstance(node, (_Function, ast.ClassDef))
            in_comprehension = isinstance(node, ast.comprehension) and child is node.target
            if not in_comprehension and (not opens_scope or _runs_outside(child, node)):
                stack.append(child)
    return out


def _bound_by(node: ast.AST) -> list[tuple[str, _Binding]]:
    """``(name, binding)`` for each name that ``node`` itself binds."""
    if isinstance(node, ast.Name):
        if isinstance(node.ctx, ast.Load):
            return []
        parent = _parent(node)
        whole = isinstance(parent, (ast.Assign, ast.AnnAssign, ast.AugAssign, ast.NamedExpr))
        if whole and isinstance(node.ctx, ast.Store):
            if parent.value is None:  # a bare annotation binds nothing
                return []
            return [(node.id, _Binding(_pos(parent), parent, parent.value))]
        return [(node.id, _Binding(_pos(node), node, None))]
    names: list[str | None] = []
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.ExceptHandler)):
        names = [node.name]
    elif isinstance(node, (ast.MatchAs, ast.MatchStar)):
        names = [node.name]
    elif isinstance(node, ast.MatchMapping):
        names = [node.rest]
    elif isinstance(node, (ast.Global, ast.Nonlocal)):
        names = list(node.names)
    elif isinstance(node, (ast.Import, ast.ImportFrom)):
        names = [a.asname or a.name.split(".")[0] for a in node.names]
    return [(n, _Binding(_pos(node), node, None)) for n in names if n]


def _parameters(function: _Function) -> set[str]:
    args = function.args
    every = [*args.posonlyargs, *args.args, *args.kwonlyargs, args.vararg, args.kwarg]
    return {a.arg for a in every if a is not None}


def _comprehension_binds(path: list[ast.AST], name: str) -> bool:
    return any(
        isinstance(target, ast.Name) and target.id == name
        for node in path
        if isinstance(node, _COMPREHENSIONS)
        for generator in node.generators
        for target in ast.walk(generator.target)
    )


def _select(
    path: list[ast.AST], bindings: list[_Binding], is_parameter: bool, *, called_later: bool
) -> list[_Binding]:
    """The bindings that can reach the last statement of ``path``.

    ``called_later``: the use is inside a nested function, which sees later assignments too.
    """
    statements = [n for n in path if isinstance(n, ast.stmt)]
    if not statements:  # a lambda body
        return [] if is_parameter else bindings
    start = _pos(statements[0])
    if any(isinstance(b.node, ast.NamedExpr) and statements[0] in _path(b.node) for b in bindings):
        return []  # ``:=`` in the statement that uses the name: which comes first is unclear
    before = [b for b in bindings if b.pos < start]
    certain = [i for i, b in enumerate(before) if _runs_before(b.node, statements)]
    if not certain and is_parameter:
        return []
    loops = [n for n in path if isinstance(n, _LOOPS)]
    later = [
        b
        for b in bindings
        if b.pos >= start and (called_later or any(n in loops for n in _path(b.node)))
    ]
    return before[certain[-1] if certain else 0 :] + later


def _path(node: ast.AST) -> list[ast.AST]:
    return _path_to_scope(node)[0]


def _runs_before(node: ast.AST, statements: list[ast.stmt]) -> bool:
    """``node`` is in the same statement list as one of ``statements``, so it always runs."""
    parent = _parent(node)
    return parent is not None and any(
        isinstance(block, list) and node in block and any(s in block for s in statements)
        for _, block in ast.iter_fields(parent)
    )
