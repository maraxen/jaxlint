---
name: using-jaxlint
description: Use when running jaxlint checks, interpreting lint violations, fixing JL-rule errors, or integrating jaxlint into a JAX workflow.
when_to_use: 'Triggers: jaxlint, lint, jax rule.'
---
# using-jaxlint

Jaxlint is a JAX-oriented linter that catches performance anti-patterns, API misuse, and documentation quality issues.

## When to use

- After writing JAX code (especially kernels with `@jax.jit`, `@jax.grad`, etc.)
- When a JL-rule violation appears in IDE/CI
- Before committing JAX changes or code reviews
- To understand why a shape-polymorphism or dispatch pattern is flagged

## Quick start

**Check a single file or directory:**
```bash
jaxlint check path/to/file.py
# or
jaxlint check src/my_jax_module/
```

**Read output:** Default (text) format is `file:line:col [SEVERITY] rule_id — message`.
To see other formats (compact, JSON, GitHub annotations, SARIF, rich table), use `--format`.

**See all rules:**
```bash
jaxlint rules
```

**Output formats and CLI flags agents commonly need:**
```bash
# Formats
jaxlint check --format text path/to/file.py      # Default: path:line:col [SEVERITY] rule_id — message
jaxlint check --format compact path/to/file.py   # Compact: path:line:col: severity: message (rule_id)
jaxlint check --format json path/to/file.py      # JSON array of diagnostics
jaxlint check --format github path/to/file.py    # GitHub annotations format
jaxlint check --format rich path/to/file.py      # Colored table with Unicode

# Common options
jaxlint check --ignore JD,JM src/               # skip doc and math rules
jaxlint check --select JL src/                  # performance rules only
jaxlint check --jobs 4 src/                     # parallel workers (default: min(32, CPU count))
jaxlint check --cache-dir .cache/ src/          # enable caching

# CI: errors exit 1 by default; warnings only with --fail-on
jaxlint check src/ --fail-on warning
jaxlint check src/ --write-baseline jaxlint-baseline.json   # accept today's findings (ask the user first)
jaxlint check src/ --baseline jaxlint-baseline.json --fail-on warning   # fail on new ones only
```

**Skip checks you don't need:**
```bash
jaxlint check --doc file.py      # also run docstring/MathJax checks (off by default)
jaxlint check --no-perf file.py  # skip performance (AST) sensors only
```

## Core rules (high-frequency)

| Rule | Severity | What it catches | Quick fix |
|------|----------|-----------------|-----------|
| **JL001** | ERROR | `.at[].set()` on an existing array, read back in the same expression or the next statement | Gather first, then `jnp.where`; building a new lookup array is not flagged |
| **JL003** | ERROR | Python `for`/`while` traced inside `@jax.jit` or `@jax.grad`, except a short loop fixed in the source such as `range(3)` | Use `jax.lax.scan`, `fori_loop`, or move loop outside the kernel |
| **JL004** | ERROR | `print`/`open`/file I/O inside a JAX kernel | Move I/O outside the JIT boundary or use callbacks |
| **JL005** | WARNING, off by default | `.shape` or `jnp.shape` inside kernel (matters only for symbolic shapes) | Turn on with `strict-shapes = true` (error) or `JL005` in `select`; use shape arguments passed in |
| **JL010** | WARNING | `jnp.float64` in a file that never refers to `jax_enable_x64`: with x64 off (the default) JAX gives float32 instead | If the precision is needed, turn x64 on or check the setting; if not, use `jnp.float32`. If x64 is turned on in another file, add `# jaxlint: ignore[JL010]` |
| **JL012** | WARNING | Division in JIT kernel by a divisor with no guard against zero | If zero is possible, guard the divisor: `x + eps`, `jnp.maximum(x, eps)` or `jnp.where(ok, x, 1.0)`; the rule recognises these. If it cannot be zero, add `# jaxlint: ignore[JL012]` |
| **JL024** | WARNING | One `jax.random` key drawn from twice in a scope (a draw or split of an already-consumed key), or drawn from on every pass of a loop, with no split or fold_in between | `key, sub = jax.random.split(key)` before each draw; deliberate reuse: `# jaxlint: ignore[JL024]` |
| **JD001** | ERROR | Public function/class missing docstring | Add a docstring (no underscores in name → public) |
| **JD002** | ERROR | Docstring missing required section (e.g., Parameters, Returns) | Add the section; configure `required-sections` in config |
| **JD004** | WARNING | Docstring Parameters do not cover all function arguments | Document all parameters in the docstring |
| **JD005** | WARNING | Function has return annotation but lacks Returns section in docstring | Add Returns section to docstring |

The `JD` and `JM` rules run in `jaxlint check` only with `--doc` or when `select` names them; `jaxlint doc` always runs them.

For the full catalog: `jaxlint rules`. Each rule has a fixture in `tests/fixtures/`.

## MCP integration

If jaxlint-mcp is available (`jaxlint[mcp]` extra installed), use these tools in MCP context:

| Tool | Purpose |
|------|---------|
| **jaxlint_check** | Run checks on filesystem paths or in-memory Python source; returns JSON diagnostics (supports `structured=true` for versioned envelope) |
| **jaxlint_rules** | List rule IDs with severity and description (same as `jaxlint rules` CLI) |
| **jaxlint_capabilities** | Return schema version, package version, and registered tool metadata |
| **jaxlint_version** | Return package version string |

Agents in MCP context can call these directly instead of shelling out to CLI. The `structured=true` mode on `jaxlint_check` returns metadata (elapsed time, paths resolved) and error detail.

## LSP

Start the language server with `jaxlint-lsp` or `python -m jaxlint.lsp` (requires `jaxlint[lsp]` extra). It publishes diagnostics for any open `.py` file over stdio; wire your editor to launch it. Diagnostics refresh with a 200 ms debounce on file changes.

**Configuration:** The server discovers `jaxlint.toml` or `[tool.jaxlint]` in `pyproject.toml` from the file's directory upward — same as CLI.

**No LSP code actions or formatting yet** — diagnostics only in v1.

See `docs/lsp.md` for setup details and `JAXLINT_LSP_DEBOUNCE_MS` env var to adjust timing.

## Configuration

**Suppress rules via configuration** (`jaxlint.toml` or `[tool.jaxlint]` in `pyproject.toml`):
```toml
[tool.jaxlint]
select = ["JL", "JD"]           # default: every JL rule except JL005; naming JD/JM adds docstring rules
ignore = ["JL010", "JD003"]     # rules to ignore (can also use CLI --ignore JL010,JD003)
# strict-shapes = true          # turn JL005 on, as an error
required-sections = ["Parameters", "Returns"]  # for JD002
section-order = ["Summary", "Parameters", "Returns", "Raises"]  # for JD003
docstring-style = "numpy"       # or "google", "sphinx"
fail-on = "warning"             # lowest severity that exits 1 (default "error")
baseline = "jaxlint-baseline.json"  # accepted findings, from --write-baseline
cache-dir = ".jaxlint-cache"    # on-disk diagnostic cache (speeds up repeated runs)

[tool.jaxlint.per-file-ignores]          # hyphens; globs are relative to this file's directory
"src/legacy/*.py" = ["JL001", "JL003"]  # ignore rules for legacy code
"tests/**" = ["JD001"]                  # skip docstring requirement in tests
```

See `docs/configuration.md` for all options and defaults.

## Going deeper

- **JAX fundamentals** → `using-jax` skill
- **Full rule catalog** → Run `jaxlint rules` or see docs/rules.md in the repo
- **Configuration reference** → `jaxlint init` (prints starter config) or `docs/configuration.md`
- **LSP setup by editor** → `docs/lsp.md`
- **Library API (not CLI)** → `docs/library.md` or `docs/api.md`
- **Other commands** → `jaxlint doc` (docstring-only checks), `jaxlint score` (rubric scoring), `jaxlint hlo` (HLO analysis), `jaxlint init` (create config)
