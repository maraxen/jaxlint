"""Accepted findings: record today's, then report only the ones that are not recorded.

An entry is a rule, a file, the enclosing function or class, the text of the statement and a
count. There is no line number, so a finding stays accepted when code above it moves, and comes
back when its own statement changes.
"""

from __future__ import annotations

import ast
import hashlib
import io
import json
import os
import tokenize
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any

from jaxlint.core.diagnostic import Diagnostic
from jaxlint.core.parse_context import ParsedPythonFile, load_parsed_python_file

FORMAT_VERSION = 1

# Path relative to the baseline file, rule id, enclosing scope, text (see ``_Source``).
_Key = tuple[str, str, str, str]

_FIELDS = ("path", "rule", "scope", "line")
_SCOPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
_LAYOUT = (tokenize.NL, tokenize.INDENT, tokenize.DEDENT)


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
    def parses(path: Path) -> bool:  # an unreadable or broken file has no findings to compare
        return load_parsed_python_file(path).tree is not None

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
            sources[d.path] = _Source(load_parsed_python_file(d.path))
        source = sources[d.path]
        keys.append((_relative(d.path, file), d.rule_id, source.scope(d.line), source.text(d.line)))
    return keys


class _Source:
    """Names the place of a finding without using its line number."""

    def __init__(self, parsed: ParsedPythonFile) -> None:
        # Not ``splitlines``: it also splits on form feeds, which Python's line numbers do not.
        self._lines = parsed.source.split("\n")
        self._logical: dict[int, range] = {}  # the logical line that each line is part of
        self._scopes = sorted(
            (
                min([node.lineno, *(d.lineno for d in node.decorator_list)]),
                node.end_lineno or 0,
                node.name,
            )
            for node in (ast.walk(parsed.tree) if parsed.tree is not None else ())
            if isinstance(node, _SCOPES)
        )
        try:
            self._tokenize(parsed.source)
        except (tokenize.TokenError, SyntaxError):
            pass  # not seen for code that parses; what is missing counts line by line

    def _tokenize(self, source: str) -> None:
        """Find the logical lines and cut the comments off."""
        first = None
        comments: list[tuple[int, int]] = []
        for token in tokenize.generate_tokens(io.StringIO(source).readline):
            if token.type == tokenize.COMMENT:
                comments.append(token.start)
            elif token.type == tokenize.NEWLINE:
                lines = range(first or token.start[0], token.start[0] + 1)
                self._logical.update(dict.fromkeys(lines, lines))
                first = None
            elif token.type not in _LAYOUT and first is None:
                first = token.start[0]
        for line, column in comments:
            self._lines[line - 1] = self._lines[line - 1][:column]

    def scope(self, line: int) -> str:
        """``Class.function`` around ``line``, decorators included."""
        return ".".join(name for start, end, name in self._scopes if start <= line <= end)

    def text(self, line: int) -> str:
        """The code on ``line``, plus a digest of its logical line when that has several lines.

        The digest matters for docstrings, which are reported on their opening quotes, and for
        a change further down in a long expression. A loop or function counts by its header.
        """
        if not 0 < line <= len(self._lines):
            return ""
        text = self._lines[line - 1].strip()
        logical = self._logical.get(line, range(line, line + 1))
        if len(logical) > 1:
            code = "".join("".join(self._lines[n - 1].split()) for n in logical)
            text += f" #{hashlib.sha256(code.encode()).hexdigest()[:12]}"
        return text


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
