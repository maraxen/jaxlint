"""`--fail-on`, the baseline file, and JL010's look at the x64 setting."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
from typer.testing import CliRunner

from jaxlint.cli.main import app
from jaxlint.core.config import LintConfig, load_config
from jaxlint.core.runner import diagnostics_for_python_source

ERROR = "    print(x)\n"  # JL004
WARNING = "    y = x / d\n"  # JL012
HEAD = "import jax\nimport jax.numpy as jnp\n\n\n@jax.jit\ndef f(x, d):\n"
INFO_SOURCE = (
    "import numpy as np\n\n\ndef g(x):\n    out = []\n    for b in range(n_boot):\n"
    "        out.append(stat(x, b))\n    return out\n"
)  # JL021

pytestmark = pytest.mark.unit


def _source(*lines: str) -> str:
    return HEAD + "".join(lines) + "    return x\n"


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    (tmp_path / "jaxlint.toml").write_text("[jaxlint]\n")
    (tmp_path / "src").mkdir()
    monkeypatch.chdir(tmp_path)
    return tmp_path


def run(*args: str) -> tuple[int, list[str], str]:
    """Exit code, rule ids of the reported findings, stderr."""
    result = CliRunner().invoke(app, [*args, "--format", "json"])
    found = json.loads(result.stdout) if result.stdout.strip() else []
    return result.exit_code, [d["rule_id"] for d in found], result.stderr


# --- --fail-on -----------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("source", "rule", "codes"),
    [
        (_source(ERROR), "JL004", {"error": 1, "warning": 1, "info": 1, "never": 0}),
        (_source(WARNING), "JL012", {"error": 0, "warning": 1, "info": 1, "never": 0}),
        (INFO_SOURCE, "JL021", {"error": 0, "warning": 0, "info": 1, "never": 0}),
    ],
)
def test_fail_on(project: Path, source: str, rule: str, codes: dict[str, int]) -> None:
    (project / "src/a.py").write_text(source)
    assert run("check", "src")[:2] == (codes["error"], [rule])  # as before 0.7.0
    for value, code in codes.items():
        assert run("check", "src", "--fail-on", value)[:2] == (code, [rule])
        (project / "jaxlint.toml").write_text(f'[jaxlint]\nfail-on = "{value}"\n')
        assert run("check", "src")[0] == code
        assert run("check", "src", "--fail-on", "never")[0] == 0  # the option wins


def test_fail_on_uses_overridden_severity(project: Path) -> None:
    (project / "src/a.py").write_text(_source(WARNING))
    (project / "jaxlint.toml").write_text('[jaxlint.severity-overrides]\nJL012 = "info"\n')
    assert run("check", "src", "--fail-on", "warning")[0] == 0


def test_unknown_fail_on(project: Path) -> None:
    (project / "src/a.py").write_text(_source())
    code, _, err = run("check", "src", "--fail-on", "warnings")
    assert code == 2 and "error, warning, info or never" in err
    (project / "jaxlint.toml").write_text('[jaxlint]\nfail-on = "warnings"\n')
    code, _, err = run("check", "src")
    assert code == 2 and "jaxlint.toml: [jaxlint] fail-on must be" in err


# --- baseline ------------------------------------------------------------------------------------


@pytest.fixture
def accepted(project: Path) -> Path:
    """A project whose one JL012 finding is recorded in ``base.json``."""
    (project / "src/a.py").write_text(_source(WARNING))
    code, found, err = run("check", "src", "--write-baseline", "base.json")
    assert (code, found) == (0, []) and "recorded 1 finding(s)" in err
    return project


GATE = ("check", "src", "--baseline", "base.json", "--fail-on", "warning")


@pytest.mark.parametrize(
    ("source", "new"),
    [
        (_source(WARNING), []),
        ("# moved\n\n\n" + _source("    z = 1\n", WARNING), []),
        (_source("    if d is None:\n    ", WARNING), []),  # indented further
        (_source(WARNING, WARNING), ["JL012"]),  # the same line a second time
        (_source("    y = x / (d - 1)\n"), ["JL012"]),  # the line was edited
        (_source(WARNING, ERROR), ["JL004"]),
        (_source(WARNING).replace("def f", "def h"), ["JL012"]),  # another function
        (_source(WARNING).replace("\n", "\r\n"), []),
        ("\ufeff" + _source(WARNING), []),
        ("X = '\x0c'\n" + _source(WARNING), []),  # a form feed is not a line break
    ],
)
def test_only_new_findings_are_reported(accepted: Path, source: str, new: list[str]) -> None:
    (accepted / "src/a.py").write_text(source, encoding="utf-8", newline="")
    code, found, _ = run(*GATE)
    assert (code, found) == (1 if new else 0, new)
    assert run(*GATE, "--jobs", "1")[:2] == (code, found)


def test_a_new_docstring_finding_is_not_hidden_by_a_fixed_one(project: Path) -> None:
    bad = 'def {}(x):\n    """\n    Do it.\n    """\n    return x\n\n\n'
    good = bad.replace(
        "Do it.\n",
        "Do it.\n\n    Parameters\n    ----------\n    x : int\n"
        "\n    Returns\n    -------\n    int\n",
    )
    (project / "src/a.py").write_text(bad.format("old"))
    run("doc", "src", "--write-baseline", "docs.json")
    (project / "src/a.py").write_text(good.format("old"))
    assert run("doc", "src")[:2] == (0, [])
    (project / "src/a.py").write_text(good.format("old") + bad.format("brand_new"))
    code, found, _ = run("doc", "src", "--baseline", "docs.json")
    assert code == 1 and set(found) == {"JD002"}


@pytest.mark.parametrize(
    ("before", "after"),
    [
        (
            "    y = (\n        x\n        / d\n    )\n",
            "    y = (\n        x\n        / x\n    )\n",
        ),
        ("    if x is d:\n        y = x / d\n", "    if x is d:\n        y = x / x\n"),
        (
            "    for i in range(\n        99\n    ):\n        pass\n",
            "    for i in range(\n        98\n    ):\n        pass\n",
        ),
    ],
)
def test_an_edited_statement_is_new(project: Path, before: str, after: str) -> None:
    (project / "src/a.py").write_text(_source(before))
    run("check", "src", "--write-baseline", "base.json")
    (project / "src/a.py").write_text("\n\n" + _source("    z = 1\n", before))
    assert run(*GATE)[:2] == (0, [])
    (project / "src/a.py").write_text(_source(after))
    assert run(*GATE)[0] == 1


D = "    y = x / d\n"


@pytest.mark.parametrize(
    ("before", "after"),
    [
        ("    if x / d:\n        pass\n", "    if x / d:  # why\n        # why\n\n        pass\n"),
        ("    with x / d:\n        pass\n", "    with x / d:\n\n        pass\n"),
        (D, "    # why\n    y = x / d  # why\n"),
        (
            "    y = (\n        x\n        / d\n    )\n",
            "    y = (  # a\n        x\n        # b\n\n        / d  # c\n    )\n",
        ),
        ("    s = '# not a comment'; y = x / d\n", "    s = '# not a comment'; y = x / d  # why\n"),
        ("    y = x \\\n        / d\n", "    z = 1\n    y = x \\\n        / d\n"),
    ],
)
def test_comments_and_blank_lines_do_not_matter(project: Path, before: str, after: str) -> None:
    (project / "src/a.py").write_text(_source(before))
    assert "recorded 1" in run("check", "src", "--write-baseline", "base.json")[2]
    (project / "src/a.py").write_text(_source(after))
    assert run(*GATE)[:2] == (0, [])


@pytest.mark.parametrize(
    "source",
    [
        "    if (x /\n        d): pass\n",
        "    match x:\n        case 1:\n            pass\n        case _ if (x /\n            d):\n"
        "            pass\n",
        "    try:\n        pass\n    except (x /\n        d):\n        pass\n",
        "    a = 1; y = (x /\n        d)\n",
        "    y = x \\\n        / 2 / d\n",
        "    s = f'''{x}\n    {x / d}'''\n",
    ],
)
def test_a_change_on_a_later_line_is_new(project: Path, source: str) -> None:
    (project / "src/a.py").write_text(_source(source))
    assert "recorded 1" in run("check", "src", "--write-baseline", "base.json")[2]
    assert run(*GATE)[:2] == (0, [])
    changed = source.replace("d)", "x)").replace("/ d", "/ x")
    assert changed != source
    (project / "src/a.py").write_text(_source(changed))
    assert run(*GATE)[:2] == (1, ["JL012"])


def test_recorded_path_that_became_a_folder(accepted: Path) -> None:
    (accepted / "src/a.py").unlink()
    (accepted / "src/a.py").mkdir()
    assert run(*GATE)[:2] == (0, [])


def test_loop_body_is_not_part_of_a_loop_finding(project: Path) -> None:
    (project / "src/a.py").write_text(INFO_SOURCE)
    run("check", "src", "--write-baseline", "base.json")
    (project / "src/a.py").write_text(INFO_SOURCE.replace("stat(x, b)", "stat(x, b + 1)"))
    assert run("check", "src", "--baseline", "base.json", "--fail-on", "info")[:2] == (0, [])


def test_every_block_kind_can_be_described(project: Path) -> None:
    line = "y = x / d\n"
    body = (
        "    try:\n        "
        + line
        + "    except A:\n        "
        + line
        + "    finally:\n        "
        + line
        + "    match x:\n        case 1:\n            "
        + line
        + "        case _:\n            "
        + line
        + "    with a, b:\n        "
        + line
        + "    while x:\n        "
        + line
        + "    else:\n        "
        + line
        + "    if x: "
        + line
    )
    (project / "src/a.py").write_text(_source(body))
    found = run("check", "src", "--select", "JL012")[1]
    assert len(found) == 9
    run("check", "src", "--write-baseline", "base.json")
    assert run(*GATE)[:2] == (0, [])


def test_same_line_in_another_file_is_new(accepted: Path) -> None:
    (accepted / "src/b.py").write_text(_source(WARNING))
    assert run(*GATE)[:2] == (1, ["JL012"])


def test_counts_go_to_stderr(accepted: Path) -> None:
    assert "1 accepted finding(s) not shown" in run(*GATE)[2]
    (accepted / "src/a.py").write_text(_source())
    assert "1 recorded finding(s) no longer occur" in run(*GATE)[2]


def test_stale_needs_the_rule_and_the_file_to_be_checked(accepted: Path) -> None:
    (accepted / "src/b.py").write_text(_source())
    base = ("--baseline", "base.json")
    for args in (
        ("check", "src/b.py", *base),
        ("check", "src", "--ignore", "JL012", *base),
        ("check", "src", "--no-perf", *base),
        ("doc", "src", *base),
    ):
        assert "no longer occur" not in run(*args)[2], args


def test_paths_do_not_depend_on_the_working_directory(
    accepted: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(accepted / "src")
    assert run("check", ".", "--baseline", "../base.json", "--fail-on", "warning")[:2] == (0, [])
    moved = accepted.parent / f"{accepted.name}-moved"
    accepted.rename(moved)
    monkeypatch.chdir(moved)
    assert run(*GATE)[:2] == (0, [])


def test_baseline_setting(accepted: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (accepted / "jaxlint.toml").write_text(
        '[jaxlint]\nbaseline = "base.json"\nfail-on = "warning"\n'
    )
    monkeypatch.chdir(accepted / "src")  # the setting is relative to the config file
    assert run("check", ".")[:2] == (0, [])
    # Recording again starts from all findings, not from what the setting leaves over.
    (accepted / "src/a.py").write_text(_source(WARNING, WARNING))
    assert "recorded 2 finding(s)" in run("check", ".", "--write-baseline", "../base.json")[2]
    assert run("check", ".")[:2] == (0, [])


def test_inline_ignores_come_first(accepted: Path) -> None:
    line = "    y = x / d  # jaxlint: ignore[JL012]\n"
    (accepted / "src/a.py").write_text(_source(line))
    assert "0 accepted" in run(*GATE)[2]


def test_doc_command(project: Path) -> None:
    (project / "src/a.py").write_text("def f(x):\n    return x\n")
    assert run("doc", "src")[0] == 1
    assert run("doc", "src", "--fail-on", "never")[0] == 0
    assert run("doc", "src", "--write-baseline", "docs.json")[0] == 0
    assert run("doc", "src", "--baseline", "docs.json")[:2] == (0, [])


def test_baseline_with_sarif(accepted: Path) -> None:
    result = CliRunner().invoke(app, ["check", "src", "--baseline", "base.json", "-f", "sarif"])
    assert json.loads(result.stdout)["runs"][0]["results"] == []


ENTRY = '{"path": "src/a.py", "rule": "JL012", "scope": "f", "line": "y", "count": %s}'


@pytest.mark.parametrize(
    ("content", "message"),
    [
        (None, "baseline not found"),
        ("{", "not a jaxlint baseline"),
        ("[]", "not a jaxlint baseline"),
        ("{}", "not a jaxlint baseline"),
        ('{"jaxlint-baseline": true, "findings": []}', "not a jaxlint baseline"),
        ('{"jaxlint-baseline": 2, "findings": []}', "format 2 is not supported"),
        ('{"jaxlint-baseline": 1}', "'findings' must be a list"),
        ('{"jaxlint-baseline": 1, "findings": [3]}', "broken baseline entry"),
        ('{"jaxlint-baseline": 1, "findings": [' + ENTRY % '"1"' + "]}", "broken baseline entry"),
        ('{"jaxlint-baseline": 1, "findings": [' + ENTRY % "-1" + "]}", "broken baseline entry"),
    ],
)
def test_broken_baseline(project: Path, content: str | None, message: str) -> None:
    (project / "src/a.py").write_text(_source())
    if content is not None:
        (project / "base.json").write_text(content)
    code, _, err = run("check", "src", "--baseline", "base.json")
    assert code == 2 and message in err and "base.json" in err


def test_writing_never_replaces_another_file(accepted: Path) -> None:
    source = (accepted / "src/a.py").read_text()
    code, _, err = run("check", "src", "--write-baseline", "src/a.py")
    assert code == 2 and "not overwritten" in err
    assert (accepted / "src/a.py").read_text() == source
    assert run("check", "src", "--write-baseline", "none/base.json")[0] == 2
    before = (accepted / "base.json").read_text()
    code, _, err = run("check", "scr", "--write-baseline", "base.json")
    assert code == 2 and "no Python files" in err
    assert (accepted / "base.json").read_text() == before
    assert run(*GATE, "--write-baseline", "base.json")[0] == 2


def test_file_name_that_is_not_utf8(accepted: Path) -> None:
    odd = os.fsencode(accepted / "src") + b"/odd\xff.py"
    try:
        with open(odd, "wb") as f:
            f.write(_source(WARNING).encode())
    except OSError:
        pytest.skip("the file system does not allow such a name")
    assert "recorded 2" in run("check", "src", "--write-baseline", "base.json")[2]
    assert "2 accepted" in run(*GATE)[2]


def test_syntax_error_is_not_stale(accepted: Path) -> None:
    (accepted / "src/a.py").write_text("def f(:\n")
    assert "no longer occur" not in run(*GATE)[2]


def test_written_file_is_stable(accepted: Path) -> None:
    before = (accepted / "base.json").read_text()
    assert json.loads(before) == {
        "jaxlint-baseline": 1,
        "findings": [
            {"path": "src/a.py", "rule": "JL012", "scope": "f", "line": "y = x / d", "count": 1}
        ],
    }
    run("check", "src", "--write-baseline", "base.json")
    assert (accepted / "base.json").read_text() == before


def test_config_defaults(project: Path) -> None:
    cfg = load_config(project)
    assert (cfg.fail_on, cfg.baseline) == ("error", None)


# --- JL010 ---------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("line", "flagged"),
    [
        ('jax.config.update("jax_enable_x64", True)', False),
        ("wide = jax.config.jax_enable_x64", False),
        ("from jax.experimental import enable_x64 as wide", False),
        ('os.environ["JAX_ENABLE_X64"] = "1"', False),
        ('ENV = ["JAX_ENABLE_X64=1"]', False),
        ('jax.config.update("jax_enable_x64", x64)', False),
        ('a = getattr(jax.config, "jax_enable_x64", False)', False),
        ('a = os.environ.get("JAX_ENABLE_X64", "0")', False),
        ("with enable_x64():\n    pass", False),
        ("with enable_x64(True):\n    pass", False),
        ('jax.config.update("jax_enable_x64", False)', True),
        ("jax.config.jax_enable_x64 = False", True),
        ('os.environ["JAX_ENABLE_X64"] = "0"', True),
        ('os.environ.setdefault("JAX_ENABLE_X64", "0")', True),
        ('ENV = ["JAX_ENABLE_X64=false"]', True),
        ("with jax.experimental.enable_x64(False):\n    pass", True),
        ("from jax.experimental import enable_x64\nwith enable_x64(False):\n    pass", True),
        ("from jax.experimental import enable_x64\nwith enable_x64(True):\n    pass", False),
        ('os.environ["JAX_ENABLE_X64"] = "off"', True),
        ("# needs jax_enable_x64", True),
        ('"""Needs jax_enable_x64."""', True),
        ('log("set jax_enable_x64 first")', True),
        ("x64 = True", True),
    ],
)
def test_jl010_is_silent_where_x64_is_handled(line: str, flagged: bool) -> None:
    src = f"import jax\nimport jax.numpy as jnp\n{line}\na = x.astype(jnp.float64)\n"
    found = diagnostics_for_python_source(Path("m.py"), src, cfg=LintConfig())
    assert [d.rule_id for d in found] == (["JL010"] if flagged else [])


@pytest.mark.needs_jax
def test_float64_is_float32_without_x64() -> None:
    jax = pytest.importorskip("jax")
    jnp = jax.numpy
    if jax.config.jax_enable_x64:
        pytest.skip("x64 is on")
    with pytest.warns(UserWarning, match="float64"):
        assert jnp.ones(2).astype(jnp.float64).dtype == jnp.float32
