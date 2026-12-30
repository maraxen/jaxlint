"""Default rule set, opt-in rules, and config settings that must not be ignored silently."""

from __future__ import annotations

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
    return set(rule_ids) - {"JL002"}  # the snippet is also a short jitted helper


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
        "docstring-style": '"numpy"',
        "sarif-rule-docs-base": '"https://e.org"',
    }
    lists = {"select", "ignore", "required-sections", "section-order"}
    body = "".join(f"{k} = {values.get(k, '[]' if k in lists else 'false')}\n" for k in keys)
    (tmp_path / "jaxlint.toml").write_text("[jaxlint]\n" + body, encoding="utf-8")
    assert load_config(tmp_path).warnings == ()
