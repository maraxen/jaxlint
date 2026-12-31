"""JL010 float64, JL011 ShardingSpec, JL012 division."""

from __future__ import annotations

import ast
from pathlib import Path

from jaxlint.core.diagnostic import Diagnostic, Severity
from jaxlint.core.sensors._nonzero import NonzeroChecker


def best_practices_diagnostics(tree: ast.Module, path: Path) -> list[Diagnostic]:
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            setattr(child, "parent", node)  # noqa: B010
    v = BestPracticesSensor(path, NonzeroChecker(tree))
    v.visit(tree)
    return v.diagnostics


class BestPracticesSensor(ast.NodeVisitor):
    def __init__(self, path: Path, nonzero: NonzeroChecker):
        self.path = path
        self._nonzero = nonzero
        self.diagnostics: list[Diagnostic] = []

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if isinstance(node.value, ast.Name) and node.value.id in ("jnp", "jax_np") and node.attr == "float64":
            if not (
                _is_dtype_kwarg(node) or _is_host_consumed(node) or _only_chooses_dtype(node)
            ):
                self.diagnostics.append(
                    Diagnostic(
                        "JL010",
                        Severity.WARNING,
                        "`jnp.float64` — prefer f32/bf16 unless double precision required.",
                        self.path,
                        node.lineno,
                    )
                )
        if node.attr == "ShardingSpec":
            self.diagnostics.append(
                Diagnostic(
                    "JL011",
                    Severity.WARNING,
                    "`ShardingSpec` — prefer NamedSharding + Mesh.",
                    self.path,
                    node.lineno,
                )
            )
        self.generic_visit(node)

    def visit_BinOp(self, node: ast.BinOp) -> None:
        if isinstance(node.op, ast.Div) and _is_inside_kernel(node):
            if not self._nonzero.is_guarded(node.right):
                self.diagnostics.append(
                    Diagnostic(
                        "JL012",
                        Severity.WARNING,
                        "Division `/` in JIT kernel — use safe reciprocal if divisor may be zero.",
                        self.path,
                        node.lineno,
                    )
                )
        self.generic_visit(node)


def _is_inside_kernel(node: ast.AST) -> bool:
    curr: ast.AST | None = node
    while curr:
        if isinstance(curr, ast.FunctionDef):
            return any(_has_jit_in_str(d) for d in curr.decorator_list)
        curr = getattr(curr, "parent", None)
    return False


def _has_jit_in_str(d: ast.expr) -> bool:
    return "jit" in ast.unparse(d)


def _is_dtype_kwarg(node: ast.AST) -> bool:
    """Return True when this node is the value of a dtype= keyword argument."""
    parent = getattr(node, "parent", None)
    return isinstance(parent, ast.keyword) and parent.arg == "dtype"


def _only_chooses_dtype(node: ast.AST) -> bool:
    """True for ``dtype == jnp.float64`` and for an arm of ``jnp.float64 if c else jnp.float32``.

    The first asks which precision is in use; the second picks one. Neither forces float64.
    """
    parent = getattr(node, "parent", None)
    if isinstance(parent, ast.IfExp):
        return True
    while isinstance(parent, (ast.Tuple, ast.List, ast.Set)):
        parent = getattr(parent, "parent", None)
    return isinstance(parent, ast.Compare)


def _is_host_consumed(node: ast.AST, depth: int = 6) -> bool:
    """Return True when the node is inside a float()/int()/.item() host-side call."""
    curr = node
    for _ in range(depth):
        curr = getattr(curr, "parent", None)
        if curr is None:
            return False
        if isinstance(curr, ast.Call):
            func = curr.func
            if isinstance(func, ast.Name) and func.id in ("float", "int"):
                return True
            if isinstance(func, ast.Attribute) and func.attr == "item":
                return True
    return False
