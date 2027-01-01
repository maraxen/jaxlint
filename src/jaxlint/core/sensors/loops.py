"""JL003 loops in JAX kernels.

A ``for`` over a short iterable written out in the source (``range(3)``, a literal tuple or list,
``enumerate`` or ``zip`` of those) is not flagged: it unrolls to a few steps at trace time. Neither
is a ``range`` over an array's number of axes.
"""

from __future__ import annotations

import ast
from pathlib import Path

from jaxlint.core.diagnostic import Diagnostic, Severity
from jaxlint.core.sensors._jax_names import alias_map, is_kernel_decorator


_MAX_UNROLL = 16  # longer fixed loops still cost compile time


def _constant_int(node: ast.expr) -> int | None:
    sign = 1
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        sign, node = -1, node.operand
    if isinstance(node, ast.Constant) and type(node.value) is int:
        return sign * node.value
    return None


def _fixed_length(node: ast.expr) -> int | None:
    """Number of items ``node`` yields when the source alone decides it, else None."""
    if isinstance(node, (ast.Tuple, ast.List)):
        return None if any(isinstance(e, ast.Starred) for e in node.elts) else len(node.elts)
    if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name) or not node.args:
        return None
    if node.func.id == "range" and len(node.args) <= 3 and not node.keywords:
        bounds = [_constant_int(a) for a in node.args]
        ints = [b for b in bounds if b is not None]
        if len(ints) != len(bounds) or (len(ints) == 3 and ints[2] == 0):
            return None
        try:
            return len(range(*ints))
        except OverflowError:  # longer than sys.maxsize
            return None
    if node.func.id == "enumerate":
        return _fixed_length(node.args[0])
    if node.func.id == "zip":
        lengths = [n for n in map(_fixed_length, node.args) if n is not None]
        return min(lengths, default=None)
    return None


def _is_small(node: ast.expr) -> bool:
    value = _constant_int(node)
    return value is not None and abs(value) <= _MAX_UNROLL


def _is_over_rank(node: ast.expr) -> bool:
    """True for ``range(x.ndim)`` or ``range(1, len(x.shape) - 1)``: at most one step per axis."""
    if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name):
        return False
    if node.func.id != "range" or node.keywords or not 1 <= len(node.args) <= 2:
        return False

    def is_rank(arg: ast.expr) -> bool:
        if isinstance(arg, ast.BinOp) and isinstance(arg.op, (ast.Add, ast.Sub)):
            return is_rank(arg.left) and _is_small(arg.right)
        if isinstance(arg, ast.Attribute):
            return arg.attr == "ndim"
        return (
            isinstance(arg, ast.Call)
            and isinstance(arg.func, ast.Name)
            and arg.func.id == "len"
            and len(arg.args) == 1
            and isinstance(arg.args[0], ast.Attribute)
            and arg.args[0].attr == "shape"
        )

    *start, stop = node.args
    return is_rank(stop) and all(map(_is_small, start))


def _is_short_fixed_loop(node: ast.For | ast.While) -> bool:
    if isinstance(node, ast.While):
        return False
    if _is_over_rank(node.iter):
        return True
    length = _fixed_length(node.iter)
    return length is not None and length <= _MAX_UNROLL


def loop_diagnostics(tree: ast.Module, path: Path) -> list[Diagnostic]:
    visitor = LoopSensor(path)
    visitor.visit(tree)
    return visitor.diagnostics


class LoopSensor(ast.NodeVisitor):
    def __init__(self, path: Path):
        self.path = path
        self.diagnostics: list[Diagnostic] = []
        self.aliases: dict[str, str] = {}

    def visit_Module(self, node: ast.Module) -> None:
        self.aliases = alias_map(node)
        self.generic_visit(node)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        if any(is_kernel_decorator(d, self.aliases) for d in node.decorator_list):
            for child in ast.walk(node):
                if isinstance(child, (ast.For, ast.While)) and not _is_short_fixed_loop(child):
                    self.diagnostics.append(
                        Diagnostic(
                            "JL003",
                            Severity.ERROR,
                            "Loop in JAX kernel — use jax.lax.scan / fori_loop.",
                            self.path,
                            child.lineno,
                        )
                    )
        self.generic_visit(node)
