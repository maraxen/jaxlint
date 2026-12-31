"""JL001 scatter+gather."""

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


def _read_roots(stmt: ast.stmt) -> list[ast.AST]:
    """Parts of ``stmt`` that run right away: all of a simple statement, or a compound header.

    Bodies of compound statements and of nested functions and classes are not searched (issue #26).
    """
    if isinstance(stmt, (ast.If, ast.While)):
        return [stmt.test]
    if isinstance(stmt, (ast.For, ast.AsyncFor)):
        return [stmt.iter]
    if isinstance(stmt, (ast.With, ast.AsyncWith)):
        return [item.context_expr for item in stmt.items]
    if isinstance(stmt, ast.Match):
        return [stmt.subject]
    if isinstance(
        stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Try, ast.TryStar)
    ):
        return []
    return [stmt]


def _is_existing_array_ref(node: ast.expr) -> bool:
    """True for a bare name or an attribute chain rooted at a name (``h``, ``self.h``)."""
    while isinstance(node, ast.Attribute):
        node = node.value
    return isinstance(node, ast.Name)


def _keeps_everything(index: ast.expr) -> bool:
    """True for ``[None]``, ``[None, :]`` and ``[..., None]``: they add axes and select nothing."""

    def whole(part: ast.expr) -> bool:
        if isinstance(part, ast.Slice):
            return part.lower is None and part.upper is None and part.step is None
        return isinstance(part, ast.Constant) and (part.value is None or part.value is Ellipsis)

    return all(map(whole, index.elts if isinstance(index, ast.Tuple) else [index]))


def _behind_new_axes(node: ast.expr) -> ast.expr:
    """``y`` for ``y[None]`` and ``y[...][None]``: a later subscript still reads ``y``."""
    while isinstance(node, ast.Subscript) and _keeps_everything(node.slice):
        node = node.value
    return node


class ScatterGatherVisitor(ast.NodeVisitor):
    def __init__(self, path: Path):
        self.path = path
        self.diagnostics: list[Diagnostic] = []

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

        Only the immediately next statement in the same block counts; for a compound
        statement, only its header (``if y[0] > 0:``). ``y.at[k]`` is not a read.
        """
        parent_body = getattr(node, "_parent_body", None)
        if parent_body is None or not names:
            return None
        idx = next((i for i, n in enumerate(parent_body) if n is node), None)
        if idx is None or idx + 1 >= len(parent_body):
            return None
        nxt = parent_body[idx + 1]
        for child in (n for root in _read_roots(nxt) for n in ast.walk(root)):
            if not isinstance(child, ast.Subscript) or _keeps_everything(child.slice):
                continue
            read = _behind_new_axes(child.value)
            if isinstance(child.ctx, ast.Load) and isinstance(read, ast.Name) and read.id in names:
                return read.id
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
        if isinstance(node.ctx, ast.Load) and not _keeps_everything(node.slice):
            base = self._at_set_base(_behind_new_axes(node.value))
            if base is not None:
                msg = (
                    f"`.at[].set()` on '{base}' immediately consumed via a subscript "
                    "in the same expression. Prefer gather + jnp.where."
                )
                self.diagnostics.append(
                    Diagnostic("JL001", Severity.ERROR, msg, self.path, node.lineno)
                )
        self.generic_visit(node)
