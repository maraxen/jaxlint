"""Accepted findings: record today's, then report only the ones that are not recorded.

An entry is a rule, a file, the enclosing function or class, the text of the statement and a
count. There is no line number, so a finding stays accepted when code above it moves, and comes
back when its own statement changes.
"""

from __future__ import annotations

import ast
import hashlib
import json
import os
import sys
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any

from jaxlint.core.diagnostic import Diagnostic
from jaxlint.core.parse_context import ParsedPythonFile, parse_python_source

FORMAT_VERSION = 1

# Path relative to the baseline file, rule id, enclosing scope, text (see ``_Source.describe``).
_Key = tuple[str, str, str, str]

_FIELDS = ("path", "rule", "scope", "line")
_SCOPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
_BLOCKS = (ast.stmt, ast.excepthandler, ast.match_case)


@dataclass(frozen=True)
class BaselineResult:
    """What is left after the accepted findings are taken out."""

    new: list[Diagnostic]
    accepted: int
    stale: int  # recorded findings that the checked files no longer have


def write_baseline(file: Path, diagnostics: Iterable[Diagnostic]) -> int:
    """Record ``diagnostics`` in ``file`` and return how many there are.

    Only an existing baseline is overwritten; any other file raises ``ValueError``.
    """
    if file.exists():
        try:
            _read(file)
        except ValueError as e:
            raise ValueError(f"{file} exists and is not a jaxlint baseline; not overwritten") from e
    counts = Counter(_keys(file, diagnostics))
    entries = [
        {**dict(zip(_FIELDS, key, strict=True)), "count": counts[key]} for key in sorted(counts)
    ]
    payload = {"jaxlint-baseline": FORMAT_VERSION, "findings": entries}
    try:
        # ASCII: a file name that is not valid UTF-8 could not be written otherwise.
        file.write_text(json.dumps(payload, indent=2) + "\n", encoding="ascii")
    except OSError as e:
        raise ValueError(f"{file}: cannot write the baseline: {e.strerror}") from e
    return counts.total()


def apply_baseline(
    file: Path,
    diagnostics: list[Diagnostic],
    *,
    checked: Iterable[Path],
    ran: Callable[[str, Path], bool],
) -> BaselineResult:
    """Take the findings recorded in ``file`` out of ``diagnostics``.

    ``checked`` are the files of this run and ``ran(rule_id, path)`` tells whether a rule was on
    for a file: an entry the run could not have reproduced is not stale.
    """
    left = _read(file)
    new: list[Diagnostic] = []
    for diagnostic, key in zip(diagnostics, _keys(file, diagnostics), strict=True):
        if left[key] > 0:
            left[key] -= 1
        else:
            new.append(diagnostic)
    files = {_relative(path, file): path for path in checked}

    @cache
    def parses(path: Path) -> bool:  # no findings are reported for a file with a syntax error
        return parse_python_source(path, _text(path)).tree is not None

    stale = sum(
        count
        for (path, rule, *_), count in left.items()
        if count and path in files and ran(rule, files[path]) and parses(files[path])
    )
    return BaselineResult(new=new, accepted=len(diagnostics) - len(new), stale=stale)


def _keys(file: Path, diagnostics: Iterable[Diagnostic]) -> list[_Key]:
    sources: dict[Path, _Source] = {}
    keys: list[_Key] = []
    for d in diagnostics:
        if d.path not in sources:
            sources[d.path] = _Source(parse_python_source(d.path, _text(d.path)))
        scope, text = sources[d.path].describe(d.line)
        keys.append((_relative(d.path, file), d.rule_id, scope, text))
    return keys


def _text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


class _Source:
    """Names the place of a finding without using its line number."""

    def __init__(self, parsed: ParsedPythonFile) -> None:
        # Not ``splitlines``: it also splits on form feeds, which Python's line numbers do not.
        self._lines = parsed.source.split("\n")
        self._tree = parsed.tree

    def describe(self, line: int) -> tuple[str, str]:
        """The enclosing ``Class.function``, and the text at ``line``.

        A statement on several lines adds a digest of all of them: a docstring finding is
        reported on the opening quotes, which are the same everywhere. Of a statement with a
        body, such as a loop or a function, only the header counts.
        """
        names: list[str] = []
        first, last = line, line
        body: list[ast.AST] = [self._tree] if self._tree is not None else []
        while body:
            found = None
            for node in body:
                start, end = _span(node)
                if start <= line <= end:
                    found = node
                    break
            if found is None:
                break
            inner = [n for n in ast.iter_child_nodes(found) if isinstance(n, _BLOCKS)]
            if isinstance(found, ast.stmt):
                first, end = _span(found)
                last = min([end, *(_span(n)[0] - 1 for n in inner)])
                if isinstance(found, _SCOPES):
                    names.append(found.name)
            body = list(inner)
        text = self._lines[line - 1].strip() if 0 < line <= len(self._lines) else ""
        if last > first:
            whole = "\n".join(part.strip() for part in self._lines[first - 1 : last])
            text += f" #{hashlib.sha256(whole.encode()).hexdigest()[:12]}"
        return ".".join(names), text


def _span(node: ast.AST) -> tuple[int, int]:
    """First and last line, decorators included."""
    if isinstance(node, ast.Module):
        return 0, sys.maxsize
    if isinstance(node, (ast.stmt, ast.excepthandler)):
        decorators = node.decorator_list if isinstance(node, _SCOPES) else []
        return min([node.lineno, *(d.lineno for d in decorators)]), node.end_lineno or node.lineno
    inner = [_span(n) for n in ast.iter_child_nodes(node) if isinstance(n, ast.stmt)]  # ``case``
    return min(a for a, _ in inner), max(b for _, b in inner)


def _relative(path: Path, file: Path) -> str:
    try:
        return Path(os.path.relpath(path.resolve(), file.resolve().parent)).as_posix()
    except ValueError:  # another drive on Windows
        return path.resolve().as_posix()


def _read(file: Path) -> Counter[_Key]:
    try:
        payload = json.loads(file.read_text(encoding="utf-8"))
    except FileNotFoundError as e:
        raise ValueError(f"{file}: baseline not found; create it with --write-baseline") from e
    except OSError as e:
        raise ValueError(f"{file}: cannot read the baseline: {e.strerror}") from e
    except ValueError as e:  # broken JSON or not UTF-8
        raise ValueError(f"{file}: not a jaxlint baseline: {e}") from e
    table: dict[Any, Any] = payload if isinstance(payload, dict) else {}
    version = table.get("jaxlint-baseline")
    if type(version) is not int:
        raise ValueError(f"{file}: not a jaxlint baseline")
    if version != FORMAT_VERSION:
        raise ValueError(
            f"{file}: baseline format {version} is not supported by this jaxlint "
            f"(expected {FORMAT_VERSION})"
        )
    entries = table.get("findings")
    if not isinstance(entries, list):
        raise ValueError(f"{file}: broken baseline: 'findings' must be a list")
    accepted: Counter[_Key] = Counter()
    for entry in entries:
        key, count = _parse_entry(entry, file)
        accepted[key] += count
    return accepted


def _parse_entry(entry: object, file: Path) -> tuple[_Key, int]:
    table: dict[Any, Any] = entry if isinstance(entry, dict) else {}
    path, rule, scope, line = (table.get(k) for k in _FIELDS)
    count = table.get("count")
    if (
        isinstance(path, str)
        and isinstance(rule, str)
        and isinstance(scope, str)
        and isinstance(line, str)
        and type(count) is int
        and count > 0
    ):
        return (path, rule, scope, line), count
    raise ValueError(f"{file}: broken baseline entry: {entry!r}")
