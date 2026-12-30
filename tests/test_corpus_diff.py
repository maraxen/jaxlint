"""Unit and offline end-to-end tests for scripts/corpus_diff.py.

No test touches the network. The end-to-end tests use a local git repository as the pinned
project and fake ``jaxlint`` packages whose behaviour is read from a JSON file, so each tree's
output is known in advance and proves which tree was imported.
"""

from __future__ import annotations

import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "corpus_diff.py"
_spec = importlib.util.spec_from_file_location("corpus_diff", SCRIPT)
assert _spec is not None and _spec.loader is not None
cd = importlib.util.module_from_spec(_spec)
sys.modules["corpus_diff"] = cd
_spec.loader.exec_module(cd)

SHA = "a" * 40
PROJECT = cd.Project(name="aminx", repo="maraxen/aminx", sha=SHA, path="src")
PROJECTS = {PROJECT.name: PROJECT}


def F(rule: str, path: str, line: int, message: str, project: str = "aminx") -> Any:
    return cd.Finding(project, rule, path, line, message)


def _ok_run(tree: str, findings: list[Any], project: str = "aminx") -> Any:
    return cd.RunResult(tree, project, 0.1, findings=tuple(findings))


# --------------------------------------------------------------------------- comparison


def test_added_removed_and_changed_are_separated() -> None:
    base = [F("JL001", "src/a.py", 3, "old text"), F("JL002", "src/a.py", 5, "gone")]
    head = [F("JL001", "src/a.py", 3, "new text"), F("JL003", "src/b.py", 1, "fresh")]
    added, removed, changed = cd.compare(base, head)
    assert added == [F("JL003", "src/b.py", 1, "fresh")]
    assert removed == [F("JL002", "src/a.py", 5, "gone")]
    assert changed == [
        cd.Changed(F("JL001", "src/a.py", 3, "old text"), F("JL001", "src/a.py", 3, "new text"))
    ]


def test_duplicate_findings_on_one_line_are_counted_as_a_multiset() -> None:
    same = F("JL010", "src/a.py", 4, "msg")
    # Two identical in base, one in head: one removal, nothing else.
    added, removed, changed = cd.compare([same, same], [same])
    assert (added, removed, changed) == ([], [same], [])
    # One in base, two in head on the same line: the second one is added.
    other = F("JL010", "src/a.py", 4, "second")
    added, removed, changed = cd.compare([same], [same, other])
    assert (added, removed, changed) == ([other], [], [])


def test_duplicates_with_different_messages_pair_up_as_changed() -> None:
    old = F("JL010", "src/a.py", 4, "a")
    new_b = F("JL010", "src/a.py", 4, "b")
    new_c = F("JL010", "src/a.py", 4, "c")
    added, removed, changed = cd.compare([old, old], [new_b, new_c])
    assert added == []
    assert removed == []
    assert [(c.before.message, c.after.message) for c in changed] == [("a", "b"), ("a", "c")]


def test_no_differences_gives_empty_comparison_and_message() -> None:
    findings = [F("JL001", "src/a.py", 1, "x")]
    assert cd.compare(findings, list(findings)) == ([], [], [])
    report = cd.build_report(
        [_ok_run("base", findings), _ok_run("head", findings)], [PROJECT], [], 0.5
    )
    text = cd.render_markdown(report)
    assert "No differences." in text
    assert "### JL001" not in text


def test_project_is_part_of_identity() -> None:
    a = F("JL001", "src/a.py", 1, "x", project="aminx")
    b = F("JL001", "src/a.py", 1, "x", project="prolix")
    added, removed, _ = cd.compare([a], [b])
    assert added == [b]
    assert removed == [a]


# --------------------------------------------------------------------------- report


def test_base_crash_excludes_project_and_is_reported() -> None:
    crashed = cd.RunResult("base", "aminx", 0.1, error="traceback on stderr", detail="boom")
    runs = [crashed, _ok_run("head", [F("JL001", "src/a.py", 1, "x")])]
    report = cd.build_report(runs, [PROJECT], [], 1.0)
    assert report.compared == []
    assert report.summaries == []
    text = cd.render_markdown(report)
    assert "### Crashed runs" in text
    assert "base / aminx: traceback on stderr" in text
    assert "Not compared because of a crash: aminx." in text
    assert "No differences." not in text
    assert "Nothing was compared" in text


def test_head_crash_is_reported_with_detail() -> None:
    crashed = cd.RunResult("head", "aminx", 0.1, error="timed out after 5 s")
    report = cd.build_report([_ok_run("base", []), crashed], [PROJECT], [], 1.0)
    assert [r.tree for r in report.crashes] == ["head"]
    assert "head / aminx: timed out after 5 s" in cd.render_markdown(report)


def test_table_counts_and_per_rule_sections() -> None:
    base = [F("JL001", "src/a.py", 1, "x"), F("JL001", "src/a.py", 2, "y")]
    head = [F("JL001", "src/a.py", 1, "x2"), F("JL005", "src/b.py", 9, "z")]
    report = cd.build_report([_ok_run("base", base), _ok_run("head", head)], [PROJECT], [], 1.0)
    text = cd.render_markdown(report)
    assert "| JL001 | 2 | 1 | 0 | 1 | 1 | 0/0 |" in text
    assert "| JL005 | 0 | 1 | 1 | 0 | 0 | 0/0 |" in text
    assert "### JL001" in text and "### JL005" in text


# --------------------------------------------------------------------------- rendering


def test_links_point_at_the_pinned_sha_and_repo_path() -> None:
    report = cd.build_report(
        [
            _ok_run("base", []),
            _ok_run("head", [F("JL001", "src/aminx/a.py", 7, "x")]),
        ],
        [PROJECT],
        [],
        1.0,
    )
    text = cd.render_markdown(report)
    assert f"https://github.com/maraxen/aminx/blob/{SHA}/src/aminx/a.py#L7" in text


def test_pipes_and_backticks_are_escaped() -> None:
    message = "uses `x` | and a|b"
    report = cd.build_report(
        [_ok_run("base", []), _ok_run("head", [F("JL001", "src/a.py", 1, message)])],
        [PROJECT],
        [],
        1.0,
    )
    text = cd.render_markdown(report)
    assert "uses \\`x\\` \\| and a\\|b" in text
    assert "`x` |" not in text


def test_cap_of_fifty_per_rule_states_how_many_were_left_out() -> None:
    head = [F("JL001", "src/a.py", n, f"m{n}") for n in range(60)]
    report = cd.build_report([_ok_run("base", []), _ok_run("head", head)], [PROJECT], [], 1.0)
    text = cd.render_markdown(report)
    assert text.count("| added |") == cd.MAX_LISTED_PER_RULE
    assert "10 more not listed (cap 50 per rule)." in text


# --------------------------------------------------------------------------- labels


def test_labels_count_only_findings_head_still_reports() -> None:
    head = [
        F("JL003", "src/m/joint.py", 281, "loop"),
        F("JL003", "src/m/tied.py", 417, "loop"),
        F("JL001", "src/a.py", 1, "x"),
    ]
    labels = [
        cd.Label("JL003", "aminx", "src/m/joint.py", 281, "wrong", "short fixed loop"),
        cd.Label("JL003", "aminx", "src/m/tied.py", 417, "right", "real loop"),
        cd.Label("JL003", "aminx", "src/gone.py", 3, "wrong", "removed by the change"),
    ]
    report = cd.build_report([_ok_run("base", head), _ok_run("head", head)], [PROJECT], labels, 1.0)
    jl003 = next(s for s in report.summaries if s.rule_id == "JL003")
    assert (jl003.right, jl003.labelled) == (1, 2)
    assert report.precision.unreported == 1
    text = cd.render_markdown(report)
    assert "| JL003 | 2 | 2 | 0 | 0 | 0 | 1/2 |" in text
    assert "Precision on labelled findings still reported by HEAD: 1/2 right (50%)." in text
    assert "1 label(s) are no longer reported by HEAD." in text


def test_labels_file_rejects_bad_verdict(tmp_path: Path) -> None:
    path = tmp_path / "corpus_labels.toml"
    path.write_text(
        '[[label]]\nrule = "JL003"\nproject = "aminx"\npath = "p.py"\nline = 1\n'
        'verdict = "maybe"\nnote = "n"\n',
        encoding="utf-8",
    )
    with pytest.raises(cd.CorpusError, match="right or wrong"):
        cd.load_labels(path)


def test_labels_file_loads_entries(tmp_path: Path) -> None:
    path = tmp_path / "corpus_labels.toml"
    path.write_text(
        '[[label]]\nrule = "JL003"\nproject = "aminx"\npath = "p.py"\nline = 1\n'
        'verdict = "wrong"\nnote = "short fixed loop, valid unrolling"\n',
        encoding="utf-8",
    )
    (label,) = cd.load_labels(path)
    assert label == cd.Label(
        "JL003", "aminx", "p.py", 1, "wrong", "short fixed loop, valid unrolling"
    )


# --------------------------------------------------------------------------- corpus file


def test_corpus_rejects_short_sha(tmp_path: Path) -> None:
    path = tmp_path / "corpus.toml"
    path.write_text(
        '[[project]]\nname = "aminx"\nrepo = "maraxen/aminx"\nsha = "abc"\npath = "src"\n',
        encoding="utf-8",
    )
    with pytest.raises(cd.CorpusError, match="40 lowercase hex"):
        cd.load_corpus(path)


def test_corpus_rejects_path_escape(tmp_path: Path) -> None:
    path = tmp_path / "corpus.toml"
    path.write_text(
        f'[[project]]\nname = "aminx"\nrepo = "maraxen/aminx"\nsha = "{SHA}"\npath = "../x"\n',
        encoding="utf-8",
    )
    with pytest.raises(cd.CorpusError, match="relative to the checkout"):
        cd.load_corpus(path)


def test_checked_in_corpus_pins_are_full_shas() -> None:
    corpus = cd.load_corpus(SCRIPT.with_name("corpus.toml"))
    assert [p.name for p in corpus] == ["aminx", "prolix", "xtrax"]
    assert all(p.repo.startswith("maraxen/") and p.path == "src" for p in corpus)


def test_fetch_skips_a_checkout_already_at_its_pin(tmp_path: Path) -> None:
    if shutil.which("git") is None:
        pytest.skip("git not installed")
    dest = tmp_path / "dest"
    sha = _git_commit(dest / "aminx")
    project = cd.Project("aminx", "maraxen/aminx", sha, "src")
    cd.fetch_project(project, dest)  # must not touch the network: HEAD already matches
    assert cd._head_sha(dest / "aminx") == sha


# --------------------------------------------------------------------------- offline runs


FAKE_MAIN = '''\
"""Fake jaxlint entry point: behaviour comes from behaviour.json next to this file."""
import json
import os
import sys
import time
from pathlib import Path

import jaxlint as _self

here = Path(__file__).resolve().parent
spec = json.loads((here / "behaviour.json").read_text(encoding="utf-8"))
scan = Path(sys.argv[sys.argv.index("check") + 1])
config = Path(sys.argv[sys.argv.index("--config") + 1])
(here / "last_run.json").write_text(
    json.dumps(
        {
            "argv": sys.argv,
            "cwd": os.getcwd(),
            "safe_path": sys.flags.safe_path,
            "jaxlint_file": str(Path(_self.__file__).resolve()),
            "config_name": config.name,
            "config_text": config.read_text(encoding="utf-8"),
        }
    ),
    encoding="utf-8",
)
entry = spec.get(scan.parent.name, {"findings": []})
mode = entry.get("mode", "ok")
if mode == "traceback":
    print("Traceback (most recent call last):", file=sys.stderr)
    sys.exit(1)
if mode == "timeout":
    time.sleep(60)
if mode == "nonjson":
    print("this is not json")
    sys.exit(0)
items = [
    {
        "rule_id": f["rule_id"],
        "severity": "warning",
        "message": f["message"],
        "path": str(scan / f["path"]),
        "line": f["line"],
        "col": 1,
        "end_line": f["line"],
        "end_col": 1,
    }
    for f in entry.get("findings", [])
]
print(json.dumps(items, indent=2))
sys.exit(1 if entry.get("exit") else 0)
'''


def write_tree(src: Path, behaviour: dict[str, Any]) -> Path:
    """Write a fake ``jaxlint`` package under ``src``; ``behaviour`` is keyed by project name."""
    pkg = src / "jaxlint"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "__main__.py").write_text(FAKE_MAIN, encoding="utf-8")
    (pkg / "behaviour.json").write_text(json.dumps(behaviour), encoding="utf-8")
    return src


def _git(cwd: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", "-C", str(cwd), *args],
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout.strip()


def _git_commit(checkout: Path) -> str:
    (checkout / "src" / "fake").mkdir(parents=True)
    (checkout / "src" / "fake" / "mod.py").write_text("x = 1\n", encoding="utf-8")
    _git(checkout, "init", "-q")
    _git(checkout, "add", "-A")
    _git(
        checkout,
        "-c",
        "user.name=test",
        "-c",
        "user.email=test@example.invalid",
        "-c",
        "commit.gpgsign=false",
        "commit",
        "-q",
        "-m",
        "init",
    )
    return _git(checkout, "rev-parse", "HEAD")


def _fake_corpus(tmp_path: Path) -> tuple[Path, Path]:
    """A corpus of one local git repo named ``fake``, pinned at its own commit."""
    dest = tmp_path / "dest"
    sha = _git_commit(dest / "fake")
    corpus = tmp_path / "corpus.toml"
    corpus.write_text(
        f'[[project]]\nname = "fake"\nrepo = "maraxen/fake"\nsha = "{sha}"\npath = "src"\n',
        encoding="utf-8",
    )
    return corpus, dest


needs_git = pytest.mark.skipif(shutil.which("git") is None, reason="git not installed")


@needs_git
def test_base_and_head_trees_are_the_ones_imported(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    corpus, dest = _fake_corpus(tmp_path)
    base = write_tree(
        tmp_path / "base" / "src",
        {
            "fake": {
                "findings": [{"rule_id": "JL001", "path": "mod.py", "line": 1, "message": "old"}]
            }
        },
    )
    head = write_tree(tmp_path / "head" / "src", {"fake": {"findings": []}})
    code = cd.main(
        [
            "diff",
            "--base",
            str(base),
            "--head",
            str(head),
            "--corpus",
            str(corpus),
            "--dest",
            str(dest),
        ]
    )
    out = capsys.readouterr().out
    assert code == 0
    # Base has one JL001 that head does not, so the table shows it removed; this can only hold
    # if the base run used the base tree's fake and the head run used the head tree's.
    assert "| JL001 | 1 | 0 | 0 | 1 | 0 | 0/0 |" in out
    base_run = json.loads((base / "jaxlint" / "last_run.json").read_text(encoding="utf-8"))
    head_run = json.loads((head / "jaxlint" / "last_run.json").read_text(encoding="utf-8"))
    assert Path(base_run["jaxlint_file"]).is_relative_to(base.resolve())
    assert Path(head_run["jaxlint_file"]).is_relative_to(head.resolve())


@needs_git
def test_run_is_isolated_from_config_cwd_and_sys_path(tmp_path: Path) -> None:
    corpus, dest = _fake_corpus(tmp_path)
    src = write_tree(tmp_path / "src", {})
    project = cd.load_corpus(corpus)[0]
    neutral = tmp_path / "neutral"
    neutral.mkdir()
    config = tmp_path / "jaxlint.toml"
    config.write_text("", encoding="utf-8")
    result = cd.run_jaxlint("head", src, project, dest, config, neutral, 60.0)
    assert not result.crashed
    run = json.loads((src / "jaxlint" / "last_run.json").read_text(encoding="utf-8"))
    assert run["safe_path"] is True
    assert run["cwd"] == str(neutral)
    assert run["config_name"] == "jaxlint.toml"
    assert run["config_text"] == ""
    assert "--jobs" in run["argv"] and "--no-doc" not in run["argv"]


@needs_git
def test_non_zero_exit_with_valid_json_is_not_a_crash(tmp_path: Path) -> None:
    corpus, dest = _fake_corpus(tmp_path)
    src = write_tree(
        tmp_path / "src",
        {
            "fake": {
                "exit": 1,
                "findings": [{"rule_id": "JL001", "path": "m.py", "line": 2, "message": "x"}],
            }
        },
    )
    project = cd.load_corpus(corpus)[0]
    config = tmp_path / "jaxlint.toml"
    config.write_text("", encoding="utf-8")
    result = cd.run_jaxlint("head", src, project, dest, config, tmp_path, 60.0)
    assert not result.crashed
    assert [f.path for f in result.findings] == ["src/m.py"]


@needs_git
@pytest.mark.parametrize(
    ("mode", "expected"),
    [("traceback", "traceback on stderr"), ("nonjson", "stdout is not JSON")],
)
def test_crash_modes_are_detected(tmp_path: Path, mode: str, expected: str) -> None:
    corpus, dest = _fake_corpus(tmp_path)
    src = write_tree(tmp_path / "src", {"fake": {"mode": mode}})
    project = cd.load_corpus(corpus)[0]
    config = tmp_path / "jaxlint.toml"
    config.write_text("", encoding="utf-8")
    result = cd.run_jaxlint("base", src, project, dest, config, tmp_path, 60.0)
    assert result.crashed
    assert expected in (result.error or "")


@needs_git
def test_timeout_is_a_crash(tmp_path: Path) -> None:
    corpus, dest = _fake_corpus(tmp_path)
    src = write_tree(tmp_path / "src", {"fake": {"mode": "timeout"}})
    project = cd.load_corpus(corpus)[0]
    config = tmp_path / "jaxlint.toml"
    config.write_text("", encoding="utf-8")
    result = cd.run_jaxlint("head", src, project, dest, config, tmp_path, 1.0)
    assert result.crashed
    assert "timed out" in (result.error or "")


@needs_git
def test_head_crash_exits_one_and_base_crash_exits_zero(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    corpus, dest = _fake_corpus(tmp_path)
    good = write_tree(tmp_path / "good" / "src", {})
    bad = write_tree(tmp_path / "bad" / "src", {"fake": {"mode": "traceback"}})

    code = cd.main(
        [
            "diff",
            "--base",
            str(bad),
            "--head",
            str(good),
            "--corpus",
            str(corpus),
            "--dest",
            str(dest),
        ]
    )
    assert code == 0
    assert "base / fake" in capsys.readouterr().out

    code = cd.main(
        [
            "diff",
            "--base",
            str(good),
            "--head",
            str(bad),
            "--corpus",
            str(corpus),
            "--dest",
            str(dest),
        ]
    )
    assert code == 1
    assert "head / fake" in capsys.readouterr().out


@needs_git
def test_non_zero_findings_never_fail_the_run(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    corpus, dest = _fake_corpus(tmp_path)
    behaviour = {
        "fake": {
            "exit": 1,
            "findings": [{"rule_id": "JL001", "path": "m.py", "line": 1, "message": "x"}],
        }
    }
    base = write_tree(tmp_path / "base" / "src", {})
    head = write_tree(tmp_path / "head" / "src", behaviour)
    code = cd.main(
        [
            "diff",
            "--base",
            str(base),
            "--head",
            str(head),
            "--corpus",
            str(corpus),
            "--dest",
            str(dest),
        ]
    )
    assert code == 0
    assert "| added | [src/m.py:1]" in capsys.readouterr().out


@needs_git
def test_tree_without_jaxlint_is_a_setup_error(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    corpus, dest = _fake_corpus(tmp_path)
    empty = tmp_path / "empty_src"
    empty.mkdir()
    good = write_tree(tmp_path / "good" / "src", {})
    code = cd.main(
        [
            "diff",
            "--base",
            str(empty),
            "--head",
            str(good),
            "--corpus",
            str(corpus),
            "--dest",
            str(dest),
        ]
    )
    # With no jaxlint under empty_src, the probe imports whatever is installed, outside the tree.
    assert code == 2
    assert "imported jaxlint from" in caplog.text


@needs_git
def test_checkout_not_at_pin_is_a_setup_error(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    corpus, dest = _fake_corpus(tmp_path)
    corpus.write_text(
        corpus.read_text(encoding="utf-8").replace(
            _git(dest / "fake", "rev-parse", "HEAD"), "b" * 40
        ),
        encoding="utf-8",
    )
    good = write_tree(tmp_path / "good" / "src", {})
    code = cd.main(
        [
            "diff",
            "--base",
            str(good),
            "--head",
            str(good),
            "--corpus",
            str(corpus),
            "--dest",
            str(dest),
        ]
    )
    assert code == 2
    assert "run `fetch` first" in caplog.text


@needs_git
def test_scan_dir_without_python_files_is_a_setup_error(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    corpus, dest = _fake_corpus(tmp_path)
    text = corpus.read_text(encoding="utf-8")
    corpus.write_text(text.replace('path = "src"', 'path = "gone"'), encoding="utf-8")
    good = str(write_tree(tmp_path / "good" / "src", {}))
    args = ["diff", "--base", good, "--head", good, "--corpus", str(corpus), "--dest", str(dest)]
    assert cd.main(args) == 2
    assert "no Python files" in caplog.text


@needs_git
def test_summary_file_is_appended(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    corpus, dest = _fake_corpus(tmp_path)
    tree = write_tree(tmp_path / "t" / "src", {})
    summary = tmp_path / "summary.md"
    summary.write_text("earlier step\n", encoding="utf-8")
    cd.main(
        [
            "diff",
            "--base",
            str(tree),
            "--head",
            str(tree),
            "--corpus",
            str(corpus),
            "--dest",
            str(dest),
            "--summary",
            str(summary),
        ]
    )
    text = summary.read_text(encoding="utf-8")
    assert text.startswith("earlier step\n## jaxlint findings diff")
    assert "No differences." in text
