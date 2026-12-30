"""Is a divisor guarded against zero? Used by JL012.

A guard is what an author writes to keep a divisor away from zero: ``x + eps``,
``jnp.maximum(x, 1.0)``, ``jnp.where(ok, x, 1.0)``. Nodes need a ``parent`` attribute.
"""

from __future__ import annotations

import ast
import re
from collections.abc import Callable, Iterator

_EPS_RE = re.compile(r"(?:^|_)(?:eps|epsilon|tiny)\d*$", re.IGNORECASE)
_Function = ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda
_Binding = tuple[ast.stmt | ast.expr, ast.expr | None]
_Holds = Callable[[ast.expr | None, frozenset[int]], bool]
_FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)
_SCOPES = (*_FUNCTIONS, ast.ClassDef, ast.Module)
_LOOPS = (ast.For, ast.AsyncFor, ast.While)
_CASTS = frozenset({"float", "asarray", "array", "float32", "float64", "bfloat16", "float16"})


def is_guarded(node: ast.expr) -> bool:
    """True when ``node`` is a nonzero constant or carries a guard against zero."""
    return _nonzero(node, frozenset())


def _number(node: ast.expr | None) -> float | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    return None


def _positive(node: ast.expr | None, seen: frozenset[int]) -> bool:
    """A positive constant, ``pi``, or something named like an epsilon."""
    number = _number(node)
    if number is not None:
        return number > 0
    if isinstance(node, ast.Attribute):
        return node.attr == "pi" or _EPS_RE.search(node.attr) is not None
    if isinstance(node, ast.Name):
        return _EPS_RE.search(node.id) is not None or _name_holds(node, seen, _positive)
    return False


def _nonzero(node: ast.expr | None, seen: frozenset[int]) -> bool:
    number = _number(node)
    if number is not None:
        return number != 0
    if isinstance(node, ast.UnaryOp):
        return isinstance(node.op, (ast.USub, ast.UAdd)) and _nonzero(node.operand, seen)
    if isinstance(node, ast.BinOp):
        if isinstance(node.op, ast.Add):
            return _positive(node.left, seen) or _positive(node.right, seen)
        if isinstance(node.op, ast.Mult):
            return _nonzero(node.left, seen) and _nonzero(node.right, seen)
        return isinstance(node.op, (ast.Pow, ast.Div)) and _nonzero(node.left, seen)
    if isinstance(node, ast.Call):
        return _guarding_call(node, seen)
    if isinstance(node, ast.Name) and _name_holds(node, seen, _nonzero):
        return True
    return _positive(node, seen)


def _guarding_call(call: ast.Call, seen: frozenset[int]) -> bool:
    func = call.func
    name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", None)
    args = call.args
    if name == "maximum":
        return any(_positive(a, seen) for a in args)
    if name == "clip":
        lower = [k.value for k in call.keywords if k.arg in ("min", "a_min")]
        return any(_positive(a, seen) for a in [*args[1:2], *lower])
    if name == "where" and len(args) == 3:
        arms = args[1:]
        return any(_nonzero(a, seen) for a in arms) and all(_number(a) != 0 for a in arms)
    if name == "sqrt" or name in _CASTS:
        return bool(args) and _nonzero(args[0], seen)
    return False


def _name_holds(name: ast.Name, seen: frozenset[int], holds: _Holds) -> bool:
    """True when ``holds`` is true of every assignment that can reach this use of ``name``."""
    scope = _scope_of(name)
    local = True
    while scope is not None:
        bindings = list(_bindings(scope, name.id))
        if bindings:
            reaching = _reaching(name, bindings) if local else bindings
            return bool(reaching) and all(
                id(stmt) not in seen and _binding_holds(stmt, value, seen | {id(stmt)}, holds)
                for stmt, value in reaching
            )
        if isinstance(scope, _FUNCTIONS) and name.id in _parameters(scope):
            return False
        scope, local = _scope_of(scope), False
    return False


def _binding_holds(stmt: ast.AST, value: ast.expr | None, seen: frozenset[int], holds: _Holds) -> bool:
    if isinstance(stmt, ast.AugAssign):
        return isinstance(stmt.op, ast.Add) and _positive(stmt.value, seen)
    return value is not None and holds(value, seen)


def _scope_of(node: ast.AST) -> ast.AST | None:
    curr = getattr(node, "parent", None)
    while curr is not None and not isinstance(curr, _SCOPES):
        curr = getattr(curr, "parent", None)
    return curr


def _parameters(function: _Function) -> set[str]:
    args = function.args
    every = [*args.posonlyargs, *args.args, *args.kwonlyargs, args.vararg, args.kwarg]
    return {a.arg for a in every if a is not None}


def _bindings(scope: ast.AST, name: str) -> Iterator[_Binding]:
    """``(statement, value)`` for each binding of ``name``; the value is None when unclear."""
    stack = list(ast.iter_child_nodes(scope))
    while stack:
        node = stack.pop()
        if isinstance(node, _SCOPES):
            continue
        stack.extend(ast.iter_child_nodes(node))
        if not (isinstance(node, ast.Name) and node.id == name and isinstance(node.ctx, ast.Store)):
            continue
        parent = getattr(node, "parent", None)
        if isinstance(parent, (ast.Assign, ast.AnnAssign)) and parent.value is not None:
            yield parent, parent.value
        elif isinstance(parent, ast.AugAssign):
            yield parent, None
        else:
            yield node, None


def _ancestors(node: ast.AST) -> list[ast.AST]:
    out: list[ast.AST] = []
    curr: ast.AST | None = node
    while curr is not None and not (out and isinstance(curr, _SCOPES)):
        out.append(curr)
        curr = getattr(curr, "parent", None)
    return out


def _reaching(use: ast.Name, bindings: list[_Binding]) -> list[_Binding]:
    """Bindings that can reach ``use``; empty when some path to it may leave the name unbound."""
    above = _ancestors(use)
    statements = [n for n in above if isinstance(n, ast.stmt)]
    start = (statements[0].lineno, statements[0].col_offset)

    def certain(stmt: ast.stmt | ast.expr) -> bool:
        """``stmt`` runs before the use on every path: both are in one statement list."""
        parent = getattr(stmt, "parent", None)
        return parent is not None and any(
            isinstance(block, list) and stmt in block and any(s in block for s in statements)
            for _, block in ast.iter_fields(parent)
        )

    def pos(stmt: ast.stmt | ast.expr) -> tuple[int, int]:
        return stmt.lineno, stmt.col_offset

    before = sorted((b for b in bindings if pos(b[0]) < start), key=lambda b: pos(b[0]))
    last = max((i for i, b in enumerate(before) if certain(b[0])), default=None)
    if last is None:
        return []
    loops = [n for n in above if isinstance(n, _LOOPS)]
    later = [
        b for b in bindings if pos(b[0]) >= start and any(n in loops for n in _ancestors(b[0]))
    ]
    return before[last:] + later
