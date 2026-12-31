"""Load lint settings from ``jaxlint.toml`` or ``pyproject.toml``.

``jaxlint.toml`` accepts a first-class ``[jaxlint]`` table or legacy ``[tool.jaxlint]``
(but not both). ``pyproject.toml`` must use ``[tool.jaxlint]`` only — a top-level
``[jaxlint]`` table is rejected.
"""

from __future__ import annotations

import difflib
import fnmatch
from dataclasses import dataclass, field, replace
from functools import lru_cache
from pathlib import Path
import tomllib
from typing import Any, NoReturn

from jaxlint.core.diagnostic import Diagnostic, Severity
from jaxlint.core.rules import KNOWN_RULE_IDS, RETIRED_RULE_IDS

DEFAULT_REQUIRED_SECTIONS = ("Parameters", "Returns")
SECTION_ORDER_DEFAULT = ("Parameters", "Returns", "Raises", "Examples", "Pseudocode", "Hardware Notes")

_VALID_SEVERITY_TOKENS = frozenset(s.value for s in Severity)

KNOWN_KEYS = (
    "select",
    "ignore",
    "docstring-style",
    "required-sections",
    "section-order",
    "strict-shapes",
    "host-loop-jnp-ops",
    "host-sync-everywhere",
    "rubric-threshold",
    "per-file-ignores",
    "cache-dir",
    "severity-overrides",
    "sarif-rule-docs-base",
    "hook-block-on-error",
    "fail-on",
    "baseline",
)

# Values of ``fail-on``: the lowest severity that makes ``check`` and ``doc`` exit with code 1.
FAIL_ON_CHOICES = ("error", "warning", "info", "never")


@dataclass
class LintConfig:
    select: frozenset[str] = frozenset()
    ignore: frozenset[str] = frozenset()
    docstring_style: str = "numpy"
    required_sections: tuple[str, ...] = DEFAULT_REQUIRED_SECTIONS
    section_order: tuple[str, ...] = SECTION_ORDER_DEFAULT
    strict_shapes: bool = False
    host_loop_jnp_ops: bool = False
    host_sync_everywhere: bool = False
    rubric_threshold: float = 0.75
    per_file_ignores: dict[str, tuple[str, ...]] = field(default_factory=dict)
    cache_dir: Path | None = None
    severity_overrides: dict[str, Severity] = field(default_factory=dict)
    sarif_rule_docs_base: str | None = None
    hook_block_on_error: bool = False
    fail_on: str = "error"
    baseline: Path | None = None  # accepted findings; read by the CLI only
    # Directory of the config file; per-file-ignores globs are relative to it.
    config_dir: Path | None = None
    # Problems in the config file that do not stop the run, such as an unknown key.
    warnings: tuple[str, ...] = ()

    @classmethod
    def default(cls) -> LintConfig:
        return cls()


def load_config(start: Path | None = None) -> LintConfig:
    """Load lint configuration from the discovery walk or a direct config file path.

    ``jaxlint.toml`` may use native ``[jaxlint]`` or legacy ``[tool.jaxlint]`` (mutually
    exclusive). ``pyproject.toml`` only allows ``[tool.jaxlint]``.

    * ``start`` is ``None`` — walk upward from the current working directory.
    * ``start`` is a directory — walk upward from ``start.resolve()`` (``[root] + root.parents``).
    * ``start`` is a file — parse ``jaxlint.toml`` or ``pyproject.toml`` at that path (no walk);
      relative TOML paths resolve against the directory containing the file.
    """
    if start is None:
        return _load_config_walk(Path.cwd().resolve())

    path = start.resolve()
    if path.is_file():
        if path.name not in ("jaxlint.toml", "pyproject.toml"):
            msg = (
                f"Config file must be named 'jaxlint.toml' or 'pyproject.toml' (got {path.name!r}): {path}"
            )
            raise ValueError(msg)
        return _parse_tool_jaxlint(path)

    return _load_config_walk(path)


def _load_config_walk(root: Path) -> LintConfig:
    for candidate in [root, *root.parents]:
        jxl = candidate / "jaxlint.toml"
        pyr = candidate / "pyproject.toml"
        if jxl.is_file() and pyr.is_file():
            msg = f"Both jaxlint.toml and pyproject.toml exist in {candidate}; keep only one."
            raise ValueError(msg)
        if jxl.is_file():
            return _parse_tool_jaxlint(jxl)
        if pyr.is_file():
            return _parse_tool_jaxlint(pyr)
    return LintConfig.default()


def _parse_severity_value(
    raw: object, *, key: str, path: Path, section_label: str
) -> Severity:
    if not isinstance(raw, str):
        msg = (
            f"{path}: {section_label} severity-overrides[{key!r}] must be a string, "
            f"got {type(raw).__name__}"
        )
        raise ValueError(msg)
    s = raw.strip().lower()
    if s not in _VALID_SEVERITY_TOKENS:
        msg = f"{path}: invalid severity {raw!r} for key {key!r} (expected error, warning, or info)"
        raise ValueError(msg)
    return Severity(s)


def _validate_severity_override_keys(keys: list[str], *, path: Path, section_label: str) -> None:
    for key in keys:
        if not any(pattern_matches(rule_id, key) for rule_id in KNOWN_RULE_IDS | RETIRED_RULE_IDS):
            msg = (
                f"{path}: {section_label} severity-overrides key {key!r} "
                "does not match any known rule id"
            )
            raise ValueError(msg)


def _parse_severity_overrides_table(
    raw: dict[str, Any], *, path: Path, section_label: str
) -> dict[str, Severity]:
    if not raw:
        return {}
    out: dict[str, Severity] = {}
    for k, v in raw.items():
        if not isinstance(k, str):
            msg = (
                f"{path}: {section_label} severity-overrides keys must be strings, "
                f"got {type(k).__name__}"
            )
            raise ValueError(msg)
        out[k] = _parse_severity_value(v, key=k, path=path, section_label=section_label)
    _validate_severity_override_keys(sorted(out.keys()), path=path, section_label=section_label)
    return out


def _extract_raw_jaxlint(path: Path, data: dict[str, Any]) -> dict[str, Any]:
    """Return the jaxlint settings table after applying file-kind rules (see module docstring)."""
    raw, _section_label = _resolve_lint_raw_table(path, data)
    return raw


def _resolve_lint_raw_table(path: Path, data: dict[str, Any]) -> tuple[dict[str, Any], str]:
    """Resolve the lint config dict and TOML section label used in parse-time errors."""
    name = path.name
    tool_obj = data.get("tool")
    tool: dict[str, Any] = tool_obj if isinstance(tool_obj, dict) else {}
    has_tool_jaxlint = "jaxlint" in tool
    has_root_jaxlint = "jaxlint" in data

    if name == "pyproject.toml":
        if has_root_jaxlint:
            msg = (
                f"{path}: configure jaxlint under [tool.jaxlint] only in pyproject.toml; "
                "remove the top-level [jaxlint] table."
            )
            raise ValueError(msg)
        jaxlint_raw = tool.get("jaxlint")
        if jaxlint_raw is None:
            return {}, "[tool.jaxlint]"
        if not isinstance(jaxlint_raw, dict):
            msg = (
                f"{path}: [tool.jaxlint] must be a table, "
                f"got {type(jaxlint_raw).__name__}"
            )
            raise ValueError(msg)
        return jaxlint_raw, "[tool.jaxlint]"

    if name == "jaxlint.toml":
        if has_root_jaxlint and has_tool_jaxlint:
            msg = (
                f"{path}: jaxlint.toml cannot contain both [jaxlint] and [tool.jaxlint]; "
                "use only one section."
            )
            raise ValueError(msg)
        if has_root_jaxlint:
            native = data["jaxlint"]
            if not isinstance(native, dict):
                msg = f"{path}: [jaxlint] must be a table, got {type(native).__name__}"
                raise ValueError(msg)
            return native, "[jaxlint]"
        if has_tool_jaxlint:
            legacy = tool["jaxlint"]
            if not isinstance(legacy, dict):
                msg = (
                    f"{path}: [tool.jaxlint] must be a table, "
                    f"got {type(legacy).__name__}"
                )
                raise ValueError(msg)
            return legacy, "[tool.jaxlint]"
        return {}, "[jaxlint]"

    msg = f"Config file must be named 'jaxlint.toml' or 'pyproject.toml' (got {name!r}): {path}"
    raise ValueError(msg)


def _parse_sarif_rule_docs_base(
    raw: object, *, path: Path, section_label: str
) -> str | None:
    if raw is None:
        return None
    if not isinstance(raw, str):
        msg = (
            f"{path}: {section_label} sarif-rule-docs-base must be a string, "
            f"got {type(raw).__name__}"
        )
        raise ValueError(msg)
    s = raw.strip()
    if not s:
        msg = f"{path}: {section_label} sarif-rule-docs-base must not be empty when set"
        raise ValueError(msg)
    if not s.startswith("https://"):
        msg = (
            f"{path}: {section_label} sarif-rule-docs-base must be an https:// URL "
            f"(got {raw!r})"
        )
        raise ValueError(msg)
    return s


class _Reader:
    """Typed access to one jaxlint table; a value of the wrong type raises ``ValueError``."""

    def __init__(self, raw: dict[str, Any], path: Path, section_label: str) -> None:
        self._raw = raw
        self._dir = path.parent
        self._where = f"{path}: {section_label}"

    def _fail(self, key: str, expected: str, value: object) -> NoReturn:
        raise ValueError(f"{self._where} {key} must be {expected}, got {value!r}")

    def flag(self, key: str) -> bool:
        value = self._raw.get(key, False)
        if not isinstance(value, bool):
            self._fail(key, "true or false", value)
        return value

    def number(self, key: str, default: float) -> float:
        value = self._raw.get(key, default)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            self._fail(key, "a number", value)
        return float(value)

    def text(self, key: str, default: str) -> str:
        value = self._raw.get(key, default)
        if not isinstance(value, str):
            self._fail(key, "a string", value)
        return value

    def path(self, key: str) -> Path | None:
        """A path relative to the config file; ``None`` when unset or empty."""
        value = self.text(key, "")
        return (self._dir / value).resolve() if value else None

    def strings(self, key: str) -> tuple[str, ...]:
        return self._as_strings(key, self._raw.get(key, []))

    def string_lists(self, key: str) -> dict[str, tuple[str, ...]]:
        table = self._raw.get(key, {})
        if not isinstance(table, dict):
            self._fail(key, "a table of globs", table)
        return {k: self._as_strings(f"{key}[{k!r}]", v) for k, v in table.items()}

    def _as_strings(self, key: str, value: object) -> tuple[str, ...]:
        """A single string counts as a one-entry list, an empty one as no entries."""
        if isinstance(value, str):
            return (value,) if value else ()
        if isinstance(value, list):
            entries = tuple(v for v in value if isinstance(v, str))
            if len(entries) == len(value):
                return entries
        self._fail(key, "a string or a list of strings", value)


def _unknown_key_warnings(
    raw: dict[str, Any], path: Path, *, section_label: str
) -> tuple[str, ...]:
    out: list[str] = []
    for key in raw:
        if key in KNOWN_KEYS:
            continue
        close = difflib.get_close_matches(key.replace("_", "-"), KNOWN_KEYS, n=1, cutoff=0.8)
        hint = f"; did you mean {close[0]!r}?" if close else ""
        out.append(f"{path}: {section_label} has unknown key {key!r}, which is ignored{hint}")
    return tuple(out)


def _misplaced_table_warnings(data: dict[str, Any], path: Path) -> tuple[str, ...]:
    """Settings written outside the jaxlint table, or under a misspelled table name."""
    out: list[str] = []
    if path.name == "jaxlint.toml":
        out += [
            f"{path}: {key!r} is outside the [jaxlint] table, so it is ignored"
            for key in data
            if key not in ("jaxlint", "tool")
        ]
    tool = data.get("tool")
    for key in tool if isinstance(tool, dict) else ():
        if key != "jaxlint" and difflib.SequenceMatcher(None, key.lower(), "jaxlint").ratio() > 0.85:
            out.append(f"{path}: [tool.{key}] is ignored; did you mean [tool.jaxlint]?")
    return tuple(out)


def _lint_config_from_raw(raw: dict[str, Any], path: Path, *, section_label: str) -> LintConfig:
    read = _Reader(raw, path, section_label)
    so_raw = raw.get("severity-overrides")
    if so_raw is not None and not isinstance(so_raw, dict):
        msg = (
            f"{path}: {section_label} severity-overrides must be a table, "
            f"got {type(so_raw).__name__}"
        )
        raise ValueError(msg)
    severity_overrides = _parse_severity_overrides_table(
        so_raw or {}, path=path, section_label=section_label
    )

    srdb_raw = raw.get("sarif-rule-docs-base")
    sarif_rule_docs_base = _parse_sarif_rule_docs_base(
        srdb_raw, path=path, section_label=section_label
    )

    cfg = LintConfig(
        select=frozenset(read.strings("select")),
        ignore=frozenset(read.strings("ignore")),
        docstring_style=read.text("docstring-style", "numpy"),
        required_sections=read.strings("required-sections") or DEFAULT_REQUIRED_SECTIONS,
        section_order=read.strings("section-order") or SECTION_ORDER_DEFAULT,
        strict_shapes=read.flag("strict-shapes"),
        host_loop_jnp_ops=read.flag("host-loop-jnp-ops"),
        host_sync_everywhere=read.flag("host-sync-everywhere"),
        rubric_threshold=read.number("rubric-threshold", 0.75),
        per_file_ignores=read.string_lists("per-file-ignores"),
        severity_overrides=severity_overrides,
        sarif_rule_docs_base=sarif_rule_docs_base,
        hook_block_on_error=read.flag("hook-block-on-error"),
        config_dir=path.resolve().parent,
        warnings=_unknown_key_warnings(raw, path, section_label=section_label),
    )

    cfg.cache_dir = read.path("cache-dir")
    cfg.baseline = read.path("baseline")
    cfg.fail_on = read.text("fail-on", "error")
    if cfg.fail_on not in FAIL_ON_CHOICES:
        msg = f"{path}: {section_label} fail-on must be {fail_on_expected()}, got {cfg.fail_on!r}"
        raise ValueError(msg)
    return cfg


def fail_on_expected() -> str:
    return ", ".join(FAIL_ON_CHOICES[:-1]) + f" or {FAIL_ON_CHOICES[-1]}"


def _parse_tool_jaxlint(path: Path) -> LintConfig:
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as e:
        raise ValueError(f"{path}: not valid TOML: {e}") from e
    raw, section_label = _resolve_lint_raw_table(path, data)
    cfg = _lint_config_from_raw(raw, path, section_label=section_label)
    return replace(cfg, warnings=_misplaced_table_warnings(data, path) + cfg.warnings)


def pattern_matches(rule_id: str, pattern: str) -> bool:
    if rule_id == pattern:
        return True
    prefix = pattern.rstrip("*")
    return rule_id.startswith(prefix)


def _override_choice_sort_key(rule_id: str, pattern: str) -> tuple[int, int, str]:
    exact = 0 if pattern == rule_id else 1
    return (exact, -len(pattern.rstrip("*")), pattern)


def effective_severity(d: Diagnostic, cfg: LintConfig) -> Diagnostic:
    """Apply ``severity-overrides`` so configured severity always wins (after rule selection)."""
    if not cfg.severity_overrides:
        return d
    candidates = [k for k in cfg.severity_overrides if pattern_matches(d.rule_id, k)]
    if not candidates:
        return d
    best = min(candidates, key=lambda k: _override_choice_sort_key(d.rule_id, k))
    new_sev = cfg.severity_overrides[best]
    if new_sev is d.severity:
        return d
    return replace(d, severity=new_sev)


def doc_rules_selected(cfg: LintConfig) -> bool:
    """True when ``select`` names the docstring or MathJax rules (``JD``, ``JM001``, ...).

    They are off by default: an empty ``select`` means every rule except the opt-in ones.
    """
    return any(pattern.startswith(("JD", "JM")) for pattern in cfg.select)


def _shape_rule_wanted(cfg: LintConfig) -> bool:
    """JL005 is opt-in: a ``.shape`` read under ``jit`` is normally static and valid."""
    return cfg.strict_shapes or any(p.rstrip("*") == "JL005" for p in cfg.select)


@lru_cache(maxsize=4096)
def _parts_below(file_path: Path, config_dir: Path) -> tuple[str, ...]:
    """Path components of ``file_path`` below ``config_dir``; empty when it is not below it."""
    resolved, root = file_path.resolve(), config_dir.resolve()
    return resolved.relative_to(root).parts if resolved.is_relative_to(root) else ()


def _match_parts(parts: tuple[str, ...], globs: tuple[str, ...]) -> bool:
    if not globs:
        return not parts
    if globs[0] == "**":
        if len(globs) == 1:
            return bool(parts)
        return any(_match_parts(parts[i:], globs[1:]) for i in range(len(parts)))
    return bool(parts) and fnmatch.fnmatch(parts[0], globs[0]) and _match_parts(parts[1:], globs[1:])


def _matches_glob(file_path: Path, config_dir: Path | None, glob: str) -> bool:
    """Match ``glob`` against the path relative to ``config_dir``, or against the path as given.

    Relative to ``config_dir``, ``*`` stays within one directory and ``**`` spans any number of
    them, including none. Against the path as given, plain ``fnmatch`` rules apply.
    """
    if fnmatch.fnmatch(str(file_path), glob):
        return True
    if config_dir is None:
        return False
    return _match_parts(_parts_below(file_path.absolute(), config_dir), tuple(glob.split("/")))


def rule_enabled(rule_id: str, cfg: LintConfig, file_path: Path) -> bool:
    """Apply opt-in rules, select/ignore and per-file-ignores (glob patterns)."""
    if rule_id == "JL005" and not _shape_rule_wanted(cfg):
        return False

    def matches_any(pat_set: frozenset[str]) -> bool:
        if not pat_set:
            return False
        return any(pattern_matches(rule_id, p) for p in pat_set)

    for glob_pat, ignores in cfg.per_file_ignores.items():
        ign = ignores if isinstance(ignores, tuple) else (ignores,)
        if matches_any(frozenset(str(x) for x in ign)) and _matches_glob(
            file_path, cfg.config_dir, glob_pat
        ):
            return False

    if cfg.ignore and matches_any(cfg.ignore):
        return False
    if not cfg.select:
        return True
    return matches_any(cfg.select)


def starter_toml_snippet() -> str:
    return """[jaxlint]
# select = ["JL", "JD", "JM"]   # default: every JL rule except JL005; naming JD/JM adds the docstring rules
# ignore = ["JL012"]
docstring-style = "numpy"
required-sections = ["Parameters", "Returns"]
# section-order = ["Parameters", "Returns", "Examples"]
# strict-shapes = true          # turn JL005 on, as an error
rubric-threshold = 0.75

# cache-dir = ".jaxlint-cache"   # optional; resolved relative to the config file directory
# fail-on = "warning"           # exit 1 on warnings too; default "error"
# baseline = "jaxlint-baseline.json"   # accepted findings, from: jaxlint check --write-baseline FILE
# hook-block-on-error = false   # jaxlint-hook: block the agent's edit on a NEW error-severity finding

# Per-rule severity (after sensors); overrides strict-shapes / default rule severity.
# [jaxlint.severity-overrides]
# JL005 = "warning"

# [jaxlint.per-file-ignores]
# "tests/**" = ["JL024"]        # globs are relative to this file's directory

# Optional SARIF help links: rule helpUri = base + "/" + rule_id (HTTPS only).
# sarif-rule-docs-base = "https://example.com/docs/rules"
"""
