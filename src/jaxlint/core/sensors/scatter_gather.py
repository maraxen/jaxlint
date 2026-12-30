"""JL001 scatter+gather, JL002 short @jax.jit helper."""

from __future__ import annotations

import ast
from pathlib import Path

from jaxlint.core.diagnostic import Diagnostic, Severity


def scatter_gather_diagnostics(tree: ast.Module, path: Path) -> list[Diagnostic]:
    warnings: list[Diagnostic] = []
    sg = ScatterGatherVisitor(path)
    sg.visit(tree)
    warnings.extend(sg.diagnostics)
    return warnings


# Statements whose bodies are not searched for an immediate read (issue #26).
_COMPOUND_STMTS: tuple[type[ast.stmt], ...] = (
    ast.FunctionDef,
    ast.AsyncFunctionDef,
    ast.ClassDef,
    ast.If,
    ast.For,
    ast.AsyncFor,
    ast.While,
    ast.With,
    ast.AsyncWith,
    ast.Try,
    ast.TryStar,
    ast.Match,
)


def _is_existing_array_ref(node: ast.expr) -> bool:
    """True for a bare name or an attribute chain rooted at a name (``h``, ``self.h``)."""
    while isinstance(node, ast.Attribute):
        node = node.value
    return isinstance(node, ast.Name)


class ScatterGatherVisitor(ast.NodeVisitor):
    def __init__(self, path: Path):
        self.path = path
        self.diagnostics: list[Diagnostic] = []

    def _is_at_set(self, node: ast.AST) -> bool:
        return (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "set"
            and isinstance(node.func.value, ast.Subscript)
            and isinstance(node.func.value.value, ast.Attribute)
            and node.func.value.value.attr == "at"
        )

    def _at_set_base(self, node: ast.expr) -> str | None:
        """Return the unparsed base of ``BASE.at[...].set(...)``, or None.

        Only an existing array qualifies: a name or attribute chain such as ``h``
        or ``self.h``. A call (``jnp.empty(n)``), a subscript (``remove[order]``)
        or a chained ``.at[].set()`` has no existing array to read back.
        """
        if not isinstance(node, ast.Call):
            return None
        func = node.func
        if not isinstance(func, ast.Attribute) or func.attr != "set":
            return None
        sub = func.value
        if not isinstance(sub, ast.Subscript):
            return None
        at_chain = sub.value
        if not isinstance(at_chain, ast.Attribute) or at_chain.attr != "at":
            return None
        base = at_chain.value
        if not _is_existing_array_ref(base):
            return None
        return ast.unparse(base)

    def _immediate_read(self, node: ast.stmt, names: set[str]) -> str | None:
        """Return the target name read by the statement right after ``node``, if any.

        Only the immediately next statement in the same block counts. A compound
        statement (def, if, for, ...) is not searched, and ``y.at[k]`` is not a read.
        """
        parent_body = getattr(node, "_parent_body", None)
        if parent_body is None or not names:
            return None
        idx = next((i for i, n in enumerate(parent_body) if n is node), None)
        if idx is None or idx + 1 >= len(parent_body):
            return None
        nxt = parent_body[idx + 1]
        if isinstance(nxt, _COMPOUND_STMTS):
            return None
        for child in ast.walk(nxt):
            if (
                isinstance(child, ast.Subscript)
                and isinstance(child.ctx, ast.Load)
                and isinstance(child.value, ast.Name)
                and child.value.id in names
            ):
                return child.value.id
        return None

    def visit_Module(self, node: ast.Module) -> None:
        self._tag_parent_bodies(node)
        self.generic_visit(node)

    def _tag_parent_bodies(self, node: ast.AST) -> None:
        for _, value in ast.iter_fields(node):
            if isinstance(value, list) and value and any(isinstance(v, ast.AST) for v in value):
                for child in value:
                    if child is None:
                        continue
                    if not isinstance(child, ast.AST):
                        continue
                    child._parent_body = value  # type: ignore[attr-defined]
                    self._tag_parent_bodies(child)
            elif isinstance(value, ast.AST):
                self._tag_parent_bodies(value)

    def visit_Assign(self, node: ast.Assign) -> None:
        base = self._at_set_base(node.value)
        if base is None:
            self.generic_visit(node)
            return

        # Exempt buffer-accumulation self-updates: x = x.at[i].set(v) and
        # self.h = self.h.at[i].set(v). These appear in lax.scan bodies and
        # column-fill loops where later reads access disjoint indices.
        target_exprs = {
            ast.unparse(t) for t in node.targets if isinstance(t, (ast.Name, ast.Attribute))
        }
        if base in target_exprs:
            self.generic_visit(node)
            return

        target_names = {t.id for t in node.targets if isinstance(t, ast.Name)}
        read = self._immediate_read(node, target_names)
        if read is not None:
            msg = (
                f"`.at[].set()` on '{base}' immediately consumed via "
                f"`{read}[...]`. Prefer gather + jnp.where."
            )
            self.diagnostics.append(
                Diagnostic("JL001", Severity.ERROR, msg, self.path, node.lineno)
            )
        self.generic_visit(node)

    def visit_Subscript(self, node: ast.Subscript) -> None:
        # Same-expression form: BASE.at[i].set(v)[j] reads the scattered array directly.
        if isinstance(node.ctx, ast.Load):
            base = self._at_set_base(node.value)
            if base is not None:
                msg = (
                    f"`.at[].set()` on '{base}' immediately consumed via a subscript "
                    "in the same expression. Prefer gather + jnp.where."
                )
                self.diagnostics.append(
                    Diagnostic("JL001", Severity.ERROR, msg, self.path, node.lineno)
                )
        self.generic_visit(node)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        has_jit = any(self._decorator_is_jit(d) for d in node.decorator_list)
        if has_jit:
            body_stmts = [n for n in ast.walk(node) if isinstance(n, ast.stmt)]
            if len(body_stmts) < 15:
                self.diagnostics.append(
                    Diagnostic(
                        "JL002",
                        Severity.WARNING,
                        f"`{node.name}` has `@jax.jit` and looks like a short helper — "
                        "may prevent XLA fusion; remove JIT from helpers.",
                        self.path,
                        node.lineno,
                    )
                )
        self.generic_visit(node)

    @staticmethod
    def _decorator_is_jit(d: ast.AST) -> bool:
        if isinstance(d, ast.Attribute) and d.attr == "jit":
            return True
        return (
            isinstance(d, ast.Call)
            and isinstance(d.func, ast.Attribute)
            and d.func.attr == "jit"
        )
