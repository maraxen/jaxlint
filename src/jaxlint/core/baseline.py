"""Accepted findings: record today's, then report only the ones that are not recorded.

An entry is a rule, a file, the text of the source line and a count. There is no line number, so
a finding stays accepted when code above it moves, and comes back when its own line changes.
"""

from __future__ import annotations

import json
import os
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from jaxlint.core.diagnostic import Diagnostic

FORMAT_VERSION = 1

_Key = tuple[str, str, str]  # path relative to the baseline file, rule id, stripped source line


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
        {"path": path, "rule": rule, "line": line, "count": counts[path, rule, line]}
        for path, rule, line in sorted(counts)
    ]
    payload = {"jaxlint-baseline": FORMAT_VERSION, "findings": entries}
    try:
        file.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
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
    stale = sum(
        count
        for (path, rule, _), count in left.items()
        if path in files and ran(rule, files[path])
    )
    return BaselineResult(new=new, accepted=len(diagnostics) - len(new), stale=stale)


def _keys(file: Path, diagnostics: Iterable[Diagnostic]) -> list[_Key]:
    sources: dict[Path, list[str]] = {}
    keys: list[_Key] = []
    for d in diagnostics:
        if d.path not in sources:
            # Not ``splitlines``: it also splits on form feeds, which Python's line numbers do not.
            sources[d.path] = d.path.read_text(encoding="utf-8").split("\n")
        lines = sources[d.path]
        text = lines[d.line - 1].strip() if 0 < d.line <= len(lines) else ""
        keys.append((_relative(d.path, file), d.rule_id, text))
    return keys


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
    path, rule, line, count = (table.get(k) for k in ("path", "rule", "line", "count"))
    if (
        isinstance(path, str)
        and isinstance(rule, str)
        and isinstance(line, str)
        and type(count) is int
        and count > 0
    ):
        return (path, rule, line), count
    raise ValueError(f"{file}: broken baseline entry: {entry!r}")
