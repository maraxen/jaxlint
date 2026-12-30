"""Show which jaxlint findings a change adds or removes on pinned real JAX code.

Subcommands:

``fetch``
    Shallow-fetch the exact pinned commit of each project in a corpus file.

``diff``
    Run ``jaxlint check`` on every project for a base and a head source tree, compare the
    findings as multisets and print a Markdown report (also appended to ``--summary``).

Finding identity is ``(project, rule_id, path, line, message)``. ``path`` is relative to the
checkout root. Two findings with the same ``(project, rule_id, path, line)`` and different
messages are reported as *changed*, not as one added plus one removed.

Exit codes: 0 when the report was written (differences never fail the run); 1 when the head
tree crashed on a project; 2 for setup problems (bad corpus or label file, checkout not at its
pin, jaxlint imported from somewhere other than the requested tree).
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import tomllib
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any, cast
from urllib.parse import quote

log = logging.getLogger("corpus_diff")

GITHUB_URL = "https://github.com"
RUN_TIMEOUT_S = 900.0
GIT_TIMEOUT_S = 300.0
PROBE_TIMEOUT_S = 120.0
MAX_LISTED_PER_RULE = 50
VERDICTS = ("right", "wrong")
CORPUS_LABELS_NAME = "corpus_labels.toml"

EXIT_OK = 0
EXIT_HEAD_CRASH = 1
EXIT_SETUP = 2

_NAME_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")
_REPO_RE = re.compile(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+")
_SHA_RE = re.compile(r"[0-9a-f]{40}")
_MD_SPECIAL = re.compile(r"([\\`*_\[\]<>|])")

Key = tuple[str, str, str, int]


class CorpusError(Exception):
    """A setup problem: bad corpus or label file, checkout not at its pin, wrong import."""


@dataclass(frozen=True)
class Project:
    """One pinned repository. ``path`` is the directory scanned, relative to the checkout."""

    name: str
    repo: str
    sha: str
    path: str

    def checkout(self, dest: Path) -> Path:
        return dest / self.name

    def scan_dir(self, dest: Path) -> Path:
        return dest / self.name / self.path


@dataclass(frozen=True, order=True)
class Finding:
    """One jaxlint diagnostic. ``path`` is relative to the checkout root, POSIX style."""

    project: str
    rule_id: str
    path: str
    line: int
    message: str

    @property
    def key(self) -> Key:
        return (self.project, self.rule_id, self.path, self.line)


@dataclass(frozen=True, order=True)
class Changed:
    """Same rule, path and line in base and head, with a different message."""

    before: Finding
    after: Finding


@dataclass(frozen=True)
class Label:
    """A human verdict on one finding at one location, read from the code."""

    rule_id: str
    project: str
    path: str
    line: int
    verdict: str
    note: str

    @property
    def key(self) -> Key:
        return (self.project, self.rule_id, self.path, self.line)


@dataclass(frozen=True)
class RunResult:
    """Outcome of one ``jaxlint check`` run. ``error`` is set when the run crashed."""

    tree: str
    project: str
    seconds: float
    findings: tuple[Finding, ...] = ()
    error: str | None = None
    detail: str = ""

    @property
    def crashed(self) -> bool:
        return self.error is not None


@dataclass
class RuleSummary:
    """Counts and items for one rule. ``right`` and ``labelled`` cover HEAD's findings only."""

    rule_id: str
    base: int = 0
    head: int = 0
    added: list[Finding] = field(default_factory=list)
    removed: list[Finding] = field(default_factory=list)
    changed: list[Changed] = field(default_factory=list)
    right: int = 0
    labelled: int = 0


@dataclass
class Precision:
    right: int = 0
    labelled: int = 0
    unreported: int = 0


@dataclass
class Report:
    summaries: list[RuleSummary]
    projects: dict[str, Project]
    compared: list[str]
    crashes: list[RunResult]
    precision: Precision
    wall_seconds: float


# --------------------------------------------------------------------------- corpus files


def _read_toml(path: Path) -> dict[str, Any]:
    try:
        return tomllib.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise CorpusError(f"cannot read {path}: {exc}") from exc
    except tomllib.TOMLDecodeError as exc:
        raise CorpusError(f"{path}: invalid TOML: {exc}") from exc


def _table(value: object, what: str, source: Path) -> Mapping[str, object]:
    if not isinstance(value, dict):
        raise CorpusError(f"{source}: {what} must be a table")
    return cast(Mapping[str, object], value)


def _project_from_row(row: object, source: Path, index: int) -> Project:
    table = _table(row, f"[[project]] #{index}", source)
    fields = ("name", "repo", "sha", "path")
    values: dict[str, str] = {}
    for key in fields:
        value = table.get(key)
        if not isinstance(value, str):
            raise CorpusError(f"{source}: [[project]] #{index} needs a string '{key}'")
        values[key] = value
    if not _NAME_RE.fullmatch(values["name"]):
        raise CorpusError(f"{source}: project name {values['name']!r} is not a plain name")
    if not _REPO_RE.fullmatch(values["repo"]):
        raise CorpusError(f"{source}: repo {values['repo']!r} is not owner/name")
    if not _SHA_RE.fullmatch(values["sha"]):
        raise CorpusError(f"{source}: sha for {values['name']} must be 40 lowercase hex digits")
    rel = PurePosixPath(values["path"])
    if not values["path"] or rel.is_absolute() or ".." in rel.parts:
        raise CorpusError(f"{source}: path {values['path']!r} must be relative to the checkout")
    return Project(values["name"], values["repo"], values["sha"], values["path"])


def load_corpus(path: Path) -> list[Project]:
    """Read the pinned projects from a corpus TOML file."""
    rows = _read_toml(path).get("project")
    if not isinstance(rows, list) or not rows:
        raise CorpusError(f"{path}: needs at least one [[project]] entry")
    projects = [_project_from_row(row, path, i) for i, row in enumerate(rows, start=1)]
    names = [p.name for p in projects]
    if len(set(names)) != len(names):
        raise CorpusError(f"{path}: project names must be unique")
    return projects


def load_labels(path: Path) -> list[Label]:
    """Read ``[[label]]`` entries. Verdict must be ``right`` or ``wrong``."""
    rows = _read_toml(path).get("label", [])
    if not isinstance(rows, list):
        raise CorpusError(f"{path}: 'label' must be an array of tables")
    labels: list[Label] = []
    for i, raw in enumerate(rows, start=1):
        row = _table(raw, f"[[label]] #{i}", path)
        try:
            verdict = str(row["verdict"])
            line = row["line"]
            if verdict not in VERDICTS:
                raise CorpusError(f"{path}: label #{i} verdict must be right or wrong")
            if not isinstance(line, int):
                raise CorpusError(f"{path}: label #{i} line must be an integer")
            labels.append(
                Label(
                    rule_id=str(row["rule"]),
                    project=str(row["project"]),
                    path=str(row["path"]),
                    line=line,
                    verdict=verdict,
                    note=str(row.get("note", "")),
                )
            )
        except KeyError as exc:
            raise CorpusError(f"{path}: label #{i} is missing {exc}") from exc
    return labels


# --------------------------------------------------------------------------- git and fetch


def _git_env() -> dict[str, str]:
    """Git environment for fetches: no prompts, and no Git LFS payload downloads.

    LFS objects (large data files) are not Python source, and downloading them needs a second
    host. With smudge skipped, LFS files are left as pointers; jaxlint reads only `.py` files.
    """
    env = dict(os.environ)
    env["GIT_TERMINAL_PROMPT"] = "0"
    env["GIT_LFS_SKIP_SMUDGE"] = "1"
    return env


def _head_sha(checkout: Path) -> str | None:
    """Return the checked-out commit of a git directory, or None if there is none."""
    if not (checkout / ".git").exists():
        return None
    proc = subprocess.run(
        ["git", "-C", str(checkout), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        timeout=GIT_TIMEOUT_S,
        check=False,
        env=_git_env(),
    )
    return proc.stdout.strip() if proc.returncode == 0 else None


def _git(checkout: Path, *args: str) -> None:
    try:
        proc = subprocess.run(
            ["git", "-C", str(checkout), *args],
            capture_output=True,
            text=True,
            timeout=GIT_TIMEOUT_S,
            check=False,
            env=_git_env(),
        )
    except subprocess.TimeoutExpired as exc:
        raise CorpusError(f"git {' '.join(args)} timed out in {checkout}") from exc
    if proc.returncode != 0:
        raise CorpusError(
            f"git {' '.join(args)} failed in {checkout}: {proc.stderr.strip()[-500:]}"
        )


def fetch_project(project: Project, dest: Path) -> None:
    """Make ``dest/<name>`` a shallow checkout of exactly the pinned commit."""
    target = project.checkout(dest)
    if _head_sha(target) == project.sha:
        log.info("%s: already at %s", project.name, project.sha)
        return
    if target.exists():
        if not (target / ".git").exists():
            raise CorpusError(f"{target} exists and is not a git checkout; choose another --dest")
        log.info("%s: re-pinning to %s", project.name, project.sha)
        shutil.rmtree(target)
    target.mkdir(parents=True)
    log.info("%s: fetching %s from %s/%s", project.name, project.sha, GITHUB_URL, project.repo)
    _git(target, "init", "-q")
    _git(target, "fetch", "-q", "--depth", "1", f"{GITHUB_URL}/{project.repo}", project.sha)
    _git(target, "checkout", "-q", "FETCH_HEAD")
    got = _head_sha(target)
    if got != project.sha:
        raise CorpusError(f"{project.name}: HEAD is {got}, expected {project.sha}")


def fetch_corpus(projects: Sequence[Project], dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    for project in projects:
        fetch_project(project, dest)


def verify_checkouts(projects: Sequence[Project], dest: Path) -> None:
    """Refuse to diff unless every project is at its pin (run ``fetch`` first)."""
    for project in projects:
        got = _head_sha(project.checkout(dest))
        if got != project.sha:
            raise CorpusError(
                f"{project.name} in {dest} is at {got or 'no commit'}, expected {project.sha}; "
                "run `fetch` first"
            )
        scan_dir = project.scan_dir(dest)
        if next(scan_dir.rglob("*.py"), None) is None:
            raise CorpusError(f"{project.name}: no Python files under {scan_dir}; check its 'path'")


# --------------------------------------------------------------------------- jaxlint runs


def _python_env(src: Path) -> dict[str, str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(src)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


def _run_python(
    src: Path, cwd: Path, args: Sequence[str], timeout: float
) -> subprocess.CompletedProcess[str]:
    """Run the interpreter with ``-P`` (cwd not on sys.path) and PYTHONPATH pointing at src."""
    return subprocess.run(
        [sys.executable, "-P", *args],
        cwd=cwd,
        env=_python_env(src),
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def probe_import(src: Path, neutral: Path) -> None:
    """Fail unless ``import jaxlint`` with PYTHONPATH=src resolves inside ``src``.

    An editable install elsewhere on the path would otherwise silently make both trees the
    same code.
    """
    try:
        proc = _run_python(
            src, neutral, ["-c", "import jaxlint; print(jaxlint.__file__)"], PROBE_TIMEOUT_S
        )
    except subprocess.TimeoutExpired as exc:
        raise CorpusError(f"importing jaxlint from {src} timed out") from exc
    if proc.returncode != 0:
        raise CorpusError(f"cannot import jaxlint from {src}: {proc.stderr.strip()[-500:]}")
    imported = Path(proc.stdout.strip()).resolve()
    if not imported.is_relative_to((src / "jaxlint").resolve()):
        raise CorpusError(f"PYTHONPATH={src} imported jaxlint from {imported}")
    log.info("tree %s imports jaxlint from %s", src, imported.parent)


def _repo_relative(raw: str, checkout: Path) -> str:
    path = Path(raw)
    if path.is_absolute():
        path = path.relative_to(checkout)
    return path.as_posix()


def _findings_from_payload(payload: object, project: Project, checkout: Path) -> list[Finding]:
    if not isinstance(payload, list):
        raise ValueError("stdout JSON is not a list")
    findings: list[Finding] = []
    for raw_item in payload:
        if not isinstance(raw_item, dict):
            raise ValueError("finding is not a JSON object")
        item = cast(Mapping[str, object], raw_item)
        try:
            rule_id = item["rule_id"]
            message = item["message"]
            raw_path = item["path"]
            line = item["line"]
        except KeyError as exc:
            raise ValueError(f"malformed finding: missing {exc}") from exc
        if not (
            isinstance(rule_id, str)
            and isinstance(message, str)
            and isinstance(raw_path, str)
            and isinstance(line, int)
        ):
            raise ValueError("finding has fields of the wrong type")
        try:
            rel = _repo_relative(raw_path, checkout)
        except ValueError as exc:
            raise ValueError(f"finding path {raw_path!r} is outside the checkout") from exc
        findings.append(Finding(project.name, rule_id, rel, line, message))
    return findings


def _tail(text: str, lines: int = 15) -> str:
    return "\n".join(text.strip().splitlines()[-lines:])


def run_jaxlint(
    tree: str,
    src: Path,
    project: Project,
    dest: Path,
    config: Path,
    neutral: Path,
    timeout: float,
) -> RunResult:
    """Run ``jaxlint check`` for one project in its own process and parse the JSON result.

    ``--config`` names an empty file in a temporary directory, so neither this repository's nor
    the corpus's jaxlint settings apply. Config discovery only walks up from the cwd when no
    config is given, and the cwd is a neutral temporary directory. ``--jobs 1`` because the
    parallelism is across processes here.
    """
    checkout = project.checkout(dest).resolve()
    args = [
        "-m",
        "jaxlint",
        "check",
        str(project.scan_dir(dest)),
        "--no-doc",
        "--format",
        "json",
        "--jobs",
        "1",
        "--config",
        str(config),
    ]
    started = time.monotonic()
    try:
        proc = _run_python(src, neutral, args, timeout)
    except subprocess.TimeoutExpired:
        return RunResult(
            tree, project.name, time.monotonic() - started, error=f"timed out after {timeout:g} s"
        )
    seconds = time.monotonic() - started
    if "Traceback (most recent call last)" in proc.stderr:
        return RunResult(
            tree, project.name, seconds, error="traceback on stderr", detail=_tail(proc.stderr)
        )
    try:
        payload = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        return RunResult(
            tree,
            project.name,
            seconds,
            error=f"stdout is not JSON ({exc.msg})",
            detail=_tail(proc.stderr or proc.stdout),
        )
    try:
        findings = _findings_from_payload(payload, project, checkout)
    except ValueError as exc:
        return RunResult(tree, project.name, seconds, error=str(exc), detail=_tail(proc.stderr))
    return RunResult(tree, project.name, seconds, findings=tuple(findings))


def run_all(
    trees: Mapping[str, Path],
    projects: Sequence[Project],
    dest: Path,
    config: Path,
    neutral: Path,
    timeout: float,
) -> list[RunResult]:
    """Run every (tree, project) pair, at most ``os.cpu_count()`` processes at a time."""
    tasks = [(tree, src, project) for tree, src in trees.items() for project in projects]
    workers = max(1, min(os.cpu_count() or 1, len(tasks)))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [
            pool.submit(run_jaxlint, tree, src, project, dest, config, neutral, timeout)
            for tree, src, project in tasks
        ]
        results = [future.result() for future in futures]
    for result in results:
        if result.crashed:
            log.error("%s/%s crashed: %s", result.tree, result.project, result.error)
        else:
            log.info(
                "%s/%s: %d findings in %.1f s",
                result.tree,
                result.project,
                len(result.findings),
                result.seconds,
            )
    return results


# --------------------------------------------------------------------------- comparison


def compare(
    base: Iterable[Finding], head: Iterable[Finding]
) -> tuple[list[Finding], list[Finding], list[Changed]]:
    """Return (added, removed, changed) for two finding multisets.

    Findings sharing a ``key`` on both sides are paired in sorted order and reported as changed.
    """
    base_counts = Counter(base)
    head_counts = Counter(head)
    added_by_key = _group(list((head_counts - base_counts).elements()))
    removed_by_key = _group(list((base_counts - head_counts).elements()))
    changed: list[Changed] = []
    for key in sorted(added_by_key.keys() & removed_by_key.keys()):
        removed_here = removed_by_key[key]
        added_here = added_by_key[key]
        pairs = min(len(removed_here), len(added_here))
        changed.extend(Changed(b, a) for b, a in zip(removed_here[:pairs], added_here[:pairs]))
        removed_by_key[key] = removed_here[pairs:]
        added_by_key[key] = added_here[pairs:]
    added = sorted(f for items in added_by_key.values() for f in items)
    removed = sorted(f for items in removed_by_key.values() for f in items)
    return added, removed, sorted(changed)


def _group(findings: Iterable[Finding]) -> dict[Key, list[Finding]]:
    grouped: dict[Key, list[Finding]] = {}
    for finding in sorted(findings):
        grouped.setdefault(finding.key, []).append(finding)
    return grouped


def summarise(
    base: Sequence[Finding], head: Sequence[Finding], labels: Sequence[Label]
) -> tuple[list[RuleSummary], Precision]:
    """Per-rule counts and items, plus precision over labels that HEAD still reports."""
    added, removed, changed = compare(base, head)
    summaries = {
        rule: RuleSummary(rule)
        for rule in sorted({f.rule_id for f in base} | {f.rule_id for f in head})
    }
    for finding in base:
        summaries[finding.rule_id].base += 1
    for finding in head:
        summaries[finding.rule_id].head += 1
    for finding in added:
        summaries[finding.rule_id].added.append(finding)
    for finding in removed:
        summaries[finding.rule_id].removed.append(finding)
    for item in changed:
        summaries[item.after.rule_id].changed.append(item)

    head_keys = {f.key for f in head}
    precision = Precision()
    for label in labels:
        if label.key not in head_keys:
            precision.unreported += 1
            continue
        summary = summaries[label.rule_id]
        summary.labelled += 1
        precision.labelled += 1
        if label.verdict == "right":
            summary.right += 1
            precision.right += 1
    return list(summaries.values()), precision


def build_report(
    runs: Sequence[RunResult],
    projects: Sequence[Project],
    labels: Sequence[Label],
    wall_seconds: float,
) -> Report:
    """Compare the projects that ran cleanly on both trees; list the rest as crashes."""
    ok = {(r.tree, r.project) for r in runs if not r.crashed}
    compared = [p.name for p in projects if ("base", p.name) in ok and ("head", p.name) in ok]
    base = [f for r in runs if r.tree == "base" and r.project in compared for f in r.findings]
    head = [f for r in runs if r.tree == "head" and r.project in compared for f in r.findings]
    summaries, precision = summarise(base, head, labels)
    return Report(
        summaries=summaries,
        projects={p.name: p for p in projects},
        compared=compared,
        crashes=[r for r in runs if r.crashed],
        precision=precision,
        wall_seconds=wall_seconds,
    )


# --------------------------------------------------------------------------- Markdown


def md_escape(text: str) -> str:
    """Escape Markdown specials, pipes and backticks; keep the text on one line."""
    flat = text.replace("\r", " ").replace("\n", " ")
    return _MD_SPECIAL.sub(r"\\\1", flat)


def blob_url(project: Project, path: str, line: int) -> str:
    return f"{GITHUB_URL}/{project.repo}/blob/{project.sha}/{quote(path)}#L{line}"


def _link(project: Project, finding: Finding) -> str:
    text = md_escape(f"{finding.path}:{finding.line}")
    return f"[{text}]({blob_url(project, finding.path, finding.line)})"


def _precision_line(precision: Precision) -> str:
    if precision.labelled == 0:
        line = "Precision: no labelled finding is still reported by HEAD."
    else:
        pct = 100 * precision.right / precision.labelled
        line = (
            f"Precision on labelled findings still reported by HEAD: "
            f"{precision.right}/{precision.labelled} right ({pct:.0f}%)."
        )
    if precision.unreported:
        line += f" {precision.unreported} label(s) are no longer reported by HEAD."
    return line


def _detail_rows(
    summary: RuleSummary, projects: Mapping[str, Project]
) -> list[tuple[str, str, str]]:
    rows: list[tuple[str, str, str]] = []
    for finding in summary.added:
        rows.append(
            ("added", _link(projects[finding.project], finding), md_escape(finding.message))
        )
    for finding in summary.removed:
        rows.append(
            ("removed", _link(projects[finding.project], finding), md_escape(finding.message))
        )
    for item in summary.changed:
        before = md_escape(item.before.message)
        after = md_escape(item.after.message)
        link = _link(projects[item.after.project], item.after)
        rows.append(("changed", link, f"{before} -> {after}"))
    return rows


def render_markdown(report: Report) -> str:
    """Render the report: summary table, precision, per-rule item tables, crashes."""
    lines = ["## jaxlint findings diff on pinned real code", ""]
    compared = ", ".join(report.compared) if report.compared else "none"
    lines.append(f"Projects compared: {compared}. Wall time: {report.wall_seconds:.1f} s.")
    lines.append("")
    lines.append(_precision_line(report.precision))
    lines.append("")
    lines.append("| Rule | Base | Head | Added | Removed | Changed | Labelled right/labelled |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for s in report.summaries:
        lines.append(
            f"| {md_escape(s.rule_id)} | {s.base} | {s.head} | {len(s.added)} | "
            f"{len(s.removed)} | {len(s.changed)} | {s.right}/{s.labelled} |"
        )
    lines.append("")

    changed_rules = [s for s in report.summaries if s.added or s.removed or s.changed]
    if not changed_rules:
        lines.append(
            "No differences." if report.compared else "Nothing was compared: every project crashed."
        )
        lines.append("")
    for s in changed_rules:
        rows = _detail_rows(s, report.projects)
        shown = rows[:MAX_LISTED_PER_RULE]
        lines.append(f"### {md_escape(s.rule_id)}")
        lines.append("")
        lines.append("| Change | Location | Message |")
        lines.append("|---|---|---|")
        lines.extend(f"| {kind} | {link} | {text} |" for kind, link, text in shown)
        if len(rows) > len(shown):
            lines.append("")
            lines.append(
                f"{len(rows) - len(shown)} more not listed (cap {MAX_LISTED_PER_RULE} per rule)."
            )
        lines.append("")

    if report.crashes:
        lines.append("### Crashed runs")
        lines.append("")
        for run in report.crashes:
            lines.append(f"- {run.tree} / {md_escape(run.project)}: {md_escape(run.error or '')}")
            if run.detail:
                lines.append("")
                lines.append("```text")
                lines.append(run.detail.replace("```", "'''"))
                lines.append("```")
                lines.append("")
        excluded = sorted({run.project for run in report.crashes})
        lines.append(f"Not compared because of a crash: {', '.join(excluded)}.")
        lines.append("")
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- commands


def _default_labels(corpus: Path) -> Path | None:
    candidate = corpus.with_name(CORPUS_LABELS_NAME)
    return candidate if candidate.is_file() else None


def cmd_diff(args: argparse.Namespace) -> int:
    started = time.monotonic()
    projects = load_corpus(args.corpus)
    labels_path = args.labels or _default_labels(args.corpus)
    labels = load_labels(labels_path) if labels_path else []
    dest: Path = args.dest.resolve()
    verify_checkouts(projects, dest)
    trees = {"base": args.base.resolve(), "head": args.head.resolve()}

    with tempfile.TemporaryDirectory(prefix="corpus-diff-") as tmp:
        work = Path(tmp)
        config = work / "jaxlint.toml"
        config.write_text("", encoding="utf-8")
        neutral = work / "cwd"
        neutral.mkdir()
        for src in trees.values():
            probe_import(src, neutral)
        runs = run_all(trees, projects, dest, config, neutral, args.timeout)

    report = build_report(runs, projects, labels, time.monotonic() - started)
    text = render_markdown(report)
    print(text, end="")
    if args.summary is not None:
        with args.summary.open("a", encoding="utf-8") as handle:
            handle.write(text)
    head_crashed = any(r.crashed for r in runs if r.tree == "head")
    return EXIT_HEAD_CRASH if head_crashed else EXIT_OK


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Findings diff on pinned real JAX code.")
    sub = parser.add_subparsers(dest="command", required=True)

    fetch = sub.add_parser("fetch", help="shallow-fetch the pinned commit of each project")
    fetch.add_argument("--corpus", type=Path, required=True, help="corpus TOML file")
    fetch.add_argument("--dest", type=Path, required=True, help="directory for the checkouts")

    diff = sub.add_parser("diff", help="diff jaxlint findings between two source trees")
    diff.add_argument("--base", type=Path, required=True, help="src dir with the base jaxlint")
    diff.add_argument("--head", type=Path, required=True, help="src dir with the head jaxlint")
    diff.add_argument("--corpus", type=Path, required=True, help="corpus TOML file")
    diff.add_argument("--dest", type=Path, required=True, help="directory from `fetch`")
    diff.add_argument(
        "--summary", type=Path, default=None, help="append the Markdown report to this file"
    )
    diff.add_argument(
        "--labels",
        type=Path,
        default=None,
        help=f"label TOML (default: {CORPUS_LABELS_NAME} next to --corpus, if present)",
    )
    diff.add_argument(
        "--timeout", type=float, default=RUN_TIMEOUT_S, help="seconds allowed per jaxlint run"
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s", stream=sys.stderr)
    args = build_parser().parse_args(argv)
    try:
        if args.command == "fetch":
            fetch_corpus(load_corpus(args.corpus), args.dest.resolve())
            return EXIT_OK
        return cmd_diff(args)
    except CorpusError as exc:
        log.error("%s", exc)
        return EXIT_SETUP


if __name__ == "__main__":
    raise SystemExit(main())
