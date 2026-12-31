"""Default rule set, opt-in rules, and config settings that must not be ignored silently."""

from __future__ import annotations

import io
import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from jaxlint.cli.main import app
from jaxlint.core.config import LintConfig, load_config, rule_enabled
from jaxlint.core.runner import diagnostics_for_python_source, run_checks

runner = CliRunner()

# One finding per family: JD001 (no docstring), JL005 (.shape), JL010 (float64).
SOURCE = """import jax
import jax.numpy as jnp


@jax.jit
def f(x):
    n = x.shape[0]
    return x.astype(jnp.float64) * n
"""


def _project(root: Path, config: str = "", name: str = "pyproject.toml") -> Path:
    (root / name).write_text(config, encoding="utf-8")
    mod = root / "src" / "pkg" / "m.py"
    mod.parent.mkdir(parents=True)
    mod.write_text(SOURCE, encoding="utf-8")
    return mod


def _ids(rule_ids: list[str]) -> set[str]:
    return set(rule_ids)


def _check(*args: str) -> tuple[set[str], str, int]:
    r = runner.invoke(app, ["check", "--format", "json", *args])
    return _ids([d["rule_id"] for d in json.loads(r.stdout)]), r.stderr, r.exit_code


# --- defaults ------------------------------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.parametrize(
    ("config", "flags", "expected"),
    [
        ("", [], {"JL010"}),
        ("", ["--no-doc"], {"JL010"}),
        ("", ["--doc"], {"JL010", "JD001"}),
        ("", ["--no-perf"], {"JD001"}),
        ("", ["--no-perf", "--no-doc"], set()),
        ("", ["--select", "JD"], {"JD001"}),
        ("", ["--select", "JD001"], {"JD001"}),
        ("", ["--select", "JL"], {"JL010"}),
        ("", ["--select", "JL005"], {"JL005"}),
        ("", ["--select", "JL,JL005"], {"JL005", "JL010"}),
        ("", ["--select", "JD", "--no-doc"], set()),
        ('[tool.jaxlint]\nselect = ["JL", "JD", "JM"]\n', [], {"JL010", "JD001"}),
        ('[tool.jaxlint]\nselect = ["JL*", "JD*"]\n', [], {"JL010", "JD001"}),
        ("[tool.jaxlint]\nstrict-shapes = true\n", [], {"JL005", "JL010"}),
        ('[tool.jaxlint]\nstrict-shapes = true\nignore = ["JL005"]\n', [], {"JL010"}),
    ],
)
def test_check_rule_set(tmp_path: Path, config: str, flags: list[str], expected: set[str]) -> None:
    mod = _project(tmp_path, config)
    found, _, _ = _check(str(mod), "--config", str(tmp_path), *flags)
    assert found == expected


@pytest.mark.unit
def test_doc_command_is_unchanged(tmp_path: Path) -> None:
    mod = _project(tmp_path)
    r = runner.invoke(app, ["doc", str(mod), "--config", str(tmp_path), "--format", "json"])
    assert {d["rule_id"] for d in json.loads(r.stdout)} == {"JD001"}


@pytest.mark.unit
@pytest.mark.parametrize(
    ("select", "expected"), [((), {"JL010"}), (("JL", "JD"), {"JL010", "JD001"})]
)
def test_library_calls_follow_the_config(
    tmp_path: Path, select: tuple[str, ...], expected: set[str]
) -> None:
    """The LSP server, MCP tool and edit hook call these two without doc flags."""
    mod = _project(tmp_path)
    cfg = LintConfig(select=frozenset(select))
    assert _ids([d.rule_id for d in run_checks([mod], cfg=cfg)]) == expected
    in_memory = diagnostics_for_python_source(mod, SOURCE, cfg=cfg)
    assert _ids([d.rule_id for d in in_memory]) == expected


# --- JL010 ---------------------------------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.parametrize(
    ("line", "flagged"),
    [
        ("a = x.dtype == jnp.float64", False),
        ("a = jnp.float64 != x.dtype", False),
        ("a = x.dtype in (jnp.float32, jnp.float64)", False),
        ("a = x.dtype is jnp.float64 and y", False),
        ("a = jnp.float64 if y else jnp.float32", False),
        ("a = x.astype(jnp.float32 if y else jnp.float64)", False),
        ("a = x.astype(jnp.float64)", True),
        ("a = jnp.float64", True),
        ("a = (jnp.float32, jnp.float64)", True),
        ("a = jnp.float64(3) == y", True),
        ("a = x.astype(jnp.float64) if y else x", True),
        ("a: jnp.float64 = y", True),
    ],
)
def test_jl010_only_where_float64_is_asked_for(line: str, flagged: bool) -> None:
    src = f"import jax.numpy as jnp\n{line}\n"
    diags = diagnostics_for_python_source(Path("m.py"), src, cfg=LintConfig())
    assert [d.rule_id for d in diags] == (["JL010"] if flagged else [])


# --- per-file-ignores ----------------------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.parametrize(
    ("glob", "ignored"),
    [
        ("src/**", True),
        ("src/pkg/m.py", True),
        ("src/**/*.py", True),
        ("src/pkg/**/*.py", True),
        ("**/m.py", True),
        ("*src/**", True),
        ("*.py", True),
        ("pkg/**", False),
        ("tests/**", False),
        ("rc/**", False),
    ],
)
@pytest.mark.parametrize("where", ["root", "subdir", "absolute"])
def test_per_file_ignores_are_relative_to_the_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, glob: str, ignored: bool, where: str
) -> None:
    mod = _project(tmp_path, f'[tool.jaxlint.per-file-ignores]\n"{glob}" = ["JL010"]\n')
    monkeypatch.chdir(tmp_path if where != "subdir" else mod.parent)
    arg = {"root": "src", "subdir": "m.py", "absolute": str(mod)}[where]
    found, _, _ = _check(arg)
    assert found == (set() if ignored else {"JL010"})


@pytest.mark.unit
def test_per_file_ignores_through_a_symlinked_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = tmp_path / "real"
    real.mkdir()
    _project(real, '[tool.jaxlint.per-file-ignores]\n"src/**" = ["JL010"]\n')
    (tmp_path / "link").symlink_to(real, target_is_directory=True)
    monkeypatch.chdir(tmp_path)
    found, _, _ = _check("link/src", "--config", "link")
    assert found == set()


@pytest.mark.unit
def test_file_outside_the_config_directory_keeps_absolute_matching(tmp_path: Path) -> None:
    cfg = LintConfig(per_file_ignores={"*other/*": ("JL010",)}, config_dir=tmp_path / "proj")
    assert not rule_enabled("JL010", cfg, tmp_path / "other" / "m.py")
    assert rule_enabled("JL010", cfg, tmp_path / "third" / "m.py")


@pytest.mark.unit
def test_cache_does_not_mix_configs_from_different_directories(tmp_path: Path) -> None:
    mod = _project(tmp_path)
    cache = tmp_path / "cache"
    ignores = {"src/**": ("JL010",)}
    inner = LintConfig(per_file_ignores=ignores, config_dir=tmp_path / "src")
    outer = LintConfig(per_file_ignores=ignores, config_dir=tmp_path)
    for cfg, expected in ((inner, {"JL010"}), (outer, set()), (inner, {"JL010"})):
        assert _ids([d.rule_id for d in run_checks([mod], cfg=cfg, cache_dir=cache)]) == expected


# --- unknown keys --------------------------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.parametrize("name", ["pyproject.toml", "jaxlint.toml"])
def test_unknown_key_warns_on_stderr_only(tmp_path: Path, name: str) -> None:
    config = (
        '[tool.jaxlint]\nexclude = ["src"]\n[tool.jaxlint.per_file_ignores]\n"src/**" = "JL010"\n'
    )
    mod = _project(tmp_path, config, name)
    found, stderr, code = _check(str(mod), "--config", str(tmp_path))
    assert found == {"JL010"} and code == 0
    lines = [ln for ln in stderr.splitlines() if ln]
    assert len(lines) == 2
    assert "'exclude'" in lines[0] and "did you mean" not in lines[0]
    assert "'per_file_ignores'" in lines[1] and "'per-file-ignores'" in lines[1]
    assert all(str(tmp_path / name) in ln for ln in lines)


@pytest.mark.unit
def test_every_documented_key_is_known(tmp_path: Path) -> None:
    docs = Path(__file__).resolve().parents[1] / "docs" / "configuration.md"
    table = docs.read_text(encoding="utf-8").split("## Keys", 1)[1].split("###", 1)[0]
    keys = [ln.split("`")[1] for ln in table.splitlines() if ln.startswith("| `")]
    assert "per-file-ignores" in keys and "hook-block-on-error" in keys
    values = {"per-file-ignores": "{}", "severity-overrides": "{}", "rubric-threshold": "0.5"}
    values |= {
        "cache-dir": '"c"',
        "baseline": '"b.json"',
        "fail-on": '"error"',
        "docstring-style": '"numpy"',
        "sarif-rule-docs-base": '"https://e.org"',
    }
    lists = {"select", "ignore", "required-sections", "section-order"}
    body = "".join(f"{k} = {values.get(k, '[]' if k in lists else 'false')}\n" for k in keys)
    (tmp_path / "jaxlint.toml").write_text("[jaxlint]\n" + body, encoding="utf-8")
    assert load_config(tmp_path).warnings == ()


@pytest.mark.unit
@pytest.mark.parametrize(
    ("glob", "path", "matches"),
    [
        ("src/**/test_*.py", "src/a/test_x.py", True),
        ("src/**/test_*.py", "src/test_utils/core.py", False),
        ("src/**/gen/**/*.py", "src/x/gen/y.py", True),
        ("src/**/gen/**/*.py", "src/gen/x/y.py", True),
        ("src/**/gen/**/*.py", "src/x/y.py", False),
        ("foo**/bar.py", "foobar.py", False),
        ("src/*.py", "src/a.py", True),
        ("src/*.py", "src/pkg/a.py", False),
        ("src/*", "src/pkg/a.py", False),
    ],
)
def test_glob_components(tmp_path: Path, glob: str, path: str, matches: bool) -> None:
    cfg = LintConfig(per_file_ignores={glob: ("JL010",)}, config_dir=tmp_path)
    assert rule_enabled("JL010", cfg, tmp_path / path) is not matches


@pytest.mark.unit
@pytest.mark.parametrize(
    ("name", "config", "expected"),
    [
        (
            "jaxlint.toml",
            'select = ["JD"]\n[per-file-ignores]\n',
            ["'select'", "'per-file-ignores'"],
        ),
        ("jaxlint.toml", "[jaxlnt]\n", ["'jaxlnt'"]),
        ("pyproject.toml", "[tool.jaxlnt]\n[tool.ruff]\n[project]\n", ["[tool.jaxlnt]"]),
        ("pyproject.toml", "[tool.jaxtyping]\n[tool.pylint]\n", []),
    ],
)
def test_misplaced_settings_warn(
    tmp_path: Path, name: str, config: str, expected: list[str]
) -> None:
    (tmp_path / name).write_text(config, encoding="utf-8")
    warnings = load_config(tmp_path).warnings
    assert len(warnings) == len(expected)
    assert all(text in line for text, line in zip(expected, warnings))


@pytest.mark.unit
@pytest.mark.parametrize("command", ["doc", "score"])
def test_other_commands_warn_too(tmp_path: Path, command: str) -> None:
    mod = _project(tmp_path, "[tool.jaxlint]\nexclude = []\n")
    r = runner.invoke(app, [command, str(mod), "--config", str(tmp_path)])
    assert "'exclude'" in r.stderr


@pytest.mark.unit
def test_edit_hook_leaves_docstring_rules_off(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from jaxlint.hooks import edit_hook

    mod = _project(tmp_path, '[tool.jaxlint]\ncache-dir = "cache"\n')
    payload = {"tool_name": "Edit", "tool_input": {"file_path": str(mod)}}
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(payload)))
    edit_hook.main()
    out = capsys.readouterr().out
    assert "JL010" in out and "JD001" not in out and "JL005" not in out


# --- wrongly typed settings ----------------------------------------------------------------------


@pytest.mark.unit
def test_a_single_string_is_a_one_entry_list(tmp_path: Path) -> None:
    config = (
        'select = "JD"\nignore = "JL012"\nrequired-sections = "Returns"\nsection-order = "Raises"\n'
    )
    (tmp_path / "jaxlint.toml").write_text("[jaxlint]\n" + config, encoding="utf-8")
    cfg = load_config(tmp_path)
    assert cfg.select == {"JD"} and cfg.ignore == {"JL012"}
    assert cfg.required_sections == ("Returns",) and cfg.section_order == ("Raises",)


@pytest.mark.unit
def test_an_empty_string_is_an_empty_list(tmp_path: Path) -> None:
    config = 'select = ""\nignore = ""\nrequired-sections = ""\nsection-order = ""\n'
    (tmp_path / "jaxlint.toml").write_text("[jaxlint]\n" + config, encoding="utf-8")
    cfg, default = load_config(tmp_path), LintConfig()
    assert cfg.select == cfg.ignore == frozenset()
    assert cfg.required_sections == default.required_sections
    assert cfg.section_order == default.section_order


@pytest.mark.unit
def test_invalid_toml_names_the_file(tmp_path: Path) -> None:
    mod = _project(tmp_path, "[jaxlint\n", "jaxlint.toml")
    r = runner.invoke(app, ["check", str(mod), "--config", str(tmp_path)])
    assert r.exit_code == 2 and "jaxlint.toml: not valid TOML" in r.stderr


@pytest.mark.unit
@pytest.mark.parametrize(
    "setting",
    [
        "select = 3",
        'select = ["JL", 3]',
        "ignore = { JL012 = true }",
        "required-sections = false",
        "section-order = 1",
        "docstring-style = 1",
        'strict-shapes = "no"',
        "host-loop-jnp-ops = 0",
        'host-sync-everywhere = "false"',
        'hook-block-on-error = "false"',
        'rubric-threshold = "a"',
        "rubric-threshold = true",
        'per-file-ignores = ["x"]',
        'per-file-ignores = { "a.py" = 3 }',
        "cache-dir = 1",
        "severity-overrides = []",
    ],
)
def test_wrong_type_is_a_clear_error(tmp_path: Path, setting: str) -> None:
    mod = _project(tmp_path, f"[jaxlint]\n{setting}\n", "jaxlint.toml")
    for command in ("check", "doc", "score"):
        r = runner.invoke(app, [command, str(mod), "--config", str(tmp_path)])
        assert r.exit_code == 2 and isinstance(r.exception, SystemExit)
        assert setting.split(" ")[0] in r.stderr and "jaxlint.toml" in r.stderr
        assert r.stdout == ""


@pytest.mark.unit
def test_edit_hook_survives_a_broken_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from jaxlint.hooks import edit_hook

    mod = _project(tmp_path, '[tool.jaxlint]\nstrict-shapes = "no"\n')
    payload = {"tool_name": "Edit", "tool_input": {"file_path": str(mod)}}
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(payload)))
    assert edit_hook.main() == 0
    assert capsys.readouterr().out == ""


@pytest.mark.unit
def test_settings_may_still_name_a_retired_rule(tmp_path: Path) -> None:
    config = (
        '[jaxlint]\nselect = ["JL002", "JL003"]\nignore = ["JL002"]\n'
        '[jaxlint.severity-overrides]\nJL002 = "error"\n'
        '[jaxlint.per-file-ignores]\n"src/**" = ["JL002"]\n'
    )
    mod = _project(tmp_path, config, "jaxlint.toml")
    mod.write_text("import jax\n\n\n@jax.jit\ndef f(x):  # jaxlint: ignore[JL002]\n    return x\n")
    r = runner.invoke(app, ["check", str(mod), "--config", str(tmp_path)])
    assert r.exit_code == 0 and "JL002" not in r.stdout and r.stderr == ""
    assert "JL002" not in runner.invoke(app, ["rules"]).stdout
