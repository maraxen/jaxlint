"""JL010 float64, JL011 ShardingSpec, JL012 division."""

from __future__ import annotations

import ast
from pathlib import Path

from jaxlint.core.diagnostic import Diagnostic, Severity
from jaxlint.core.sensors._nonzero import NonzeroChecker

# Calls that set the value; ``getattr(config, name, False)`` and ``environ.get`` only read it.
_SETTERS = ("update", "setdefault", "setenv", "putenv", "enable_x64")
_OFF = ("false", "0", "", "none", "off", "no", "f", "n")


def best_practices_diagnostics(tree: ast.Module, path: Path) -> list[Diagnostic]:
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            setattr(child, "parent", node)  # noqa: B010
    v = BestPracticesSensor(path, NonzeroChecker(tree), handles_x64=_handles_x64(tree))
    v.visit(tree)
    return v.diagnostics


class BestPracticesSensor(ast.NodeVisitor):
    def __init__(self, path: Path, nonzero: NonzeroChecker, *, handles_x64: bool):
        self.path = path
        self._nonzero = nonzero
        self._handles_x64 = handles_x64
        self.diagnostics: list[Diagnostic] = []

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if isinstance(node.value, ast.Name) and node.value.id in ("jnp", "jax_np") and node.attr == "float64":
            if not (
                self._handles_x64
                or _is_dtype_kwarg(node) or _is_host_consumed(node) or _only_chooses_dtype(node)
            ):
                self.diagnostics.append(
                    Diagnostic(
                        "JL010",
                        Severity.WARNING,
                        "`jnp.float64` gives float32 unless x64 is on, and this file never refers to "
                        "`jax_enable_x64`. Turn x64 on, or ask for `jnp.float32`.",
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
            if not (self._nonzero.is_guarded(node.right) or _fills_divisor(node)):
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


def _fills_divisor(node: ast.BinOp) -> bool:
    """True for ``jnp.ones(n) / n``: with ``n`` zero there is nothing to divide."""
    left = node.left
    return (
        isinstance(left, ast.Call)
        and _called_name(left) in ("ones", "full", "eye")
        and bool(left.args)
        and ast.unparse(left.args[0]) == ast.unparse(node.right)
    )


def _handles_x64(tree: ast.Module) -> bool:
    """True when the code (not a comment or a docstring) refers to JAX's x64 setting.

    Turning it off does not count.
    """
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            text = node.id
        elif isinstance(node, ast.Attribute):
            text = node.attr
        elif isinstance(node, ast.alias) and node.asname:  # its uses have another name
            text = node.name.rpartition(".")[2]
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            text = node.value.partition("=")[0]
        else:
            continue
        if text.lower() in ("jax_enable_x64", "enable_x64") and not _turned_off(node):
            return True
    return False


def _turned_off(setting: ast.AST) -> bool:
    """True for ``update("jax_enable_x64", False)``, ``env["JAX_ENABLE_X64"] = "0"`` and such."""
    if isinstance(setting, ast.Constant) and "=" in str(setting.value):
        return str(setting.value).partition("=")[2].strip().lower() in _OFF
    node, parent = setting, getattr(setting, "parent", None)
    while isinstance(parent, (ast.Attribute, ast.Subscript)):
        node, parent = parent, getattr(parent, "parent", None)
    value: ast.expr | None = None
    if isinstance(parent, ast.Assign) and node in parent.targets:
        value = parent.value
    elif isinstance(parent, ast.Call) and _called_name(parent) in _SETTERS:
        # The argument after the setting, or the first one of ``enable_x64(False)``.
        values: list[ast.expr] = [*parent.args, *(k.value for k in parent.keywords)]
        after = next((i + 1 for i, v in enumerate(values) if v is node), 0)
        value = values[after] if after < len(values) else None
    return isinstance(value, ast.Constant) and str(value.value).strip().lower() in _OFF


def _called_name(call: ast.Call) -> str:
    return ast.unparse(call.func).rpartition(".")[2]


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
