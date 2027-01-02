# Changelog

Notable changes to jaxlint are listed here. Versions match the `version` field in [`pyproject.toml`](https://github.com/maraxen/jaxlint/blob/main/pyproject.toml) at release time.

## 0.7.2

**Fewer JL023 false alarms.** On a sample of 30 JL023 findings from real projects, 11 were right.

- JL023 no longer flags a transfer the loop needs on the host to decide what to do next.
- JL023 no longer flags chunked output written to the host to bound device memory.
- On the same sample all 11 right findings are still reported and 14 of the 19 wrong ones are gone.
- JL021 was right for 25 of 29 judged findings and is unchanged.

## 0.7.1

**Fewer false alarms.** Found by running jaxlint on 39 JAX projects.

- **`# noqa: JL012`** now silences a finding, like `# jaxlint: ignore[JL012]`. A bare `# noqa` still does not.
- **JL001** no longer treats `x.at[i].set(v)[None]` as a read: the index only adds an axis.
- **JL003** no longer flags `for _ in range(len(x.shape) - 1)` or `range(x.ndim)`.
- **JL012** no longer flags division by a size (`x.shape[0]`, `len(x)`, a name unpacked from `x.shape`) or `jnp.ones(n) / n`.

## 0.7.0

**CI can now fail on warnings, and on new findings only.** Defaults are unchanged: `check` and `doc` still exit with code 1 for errors only.

- **`--fail-on`** (setting `fail-on`): the lowest severity that fails the run: `error`, `warning`, `info` or `never`.
- **Baseline:** `--write-baseline FILE` records today's findings, and `--baseline FILE` (setting `baseline`) reports only the others. Findings are matched by function and statement text, not by line number. See [Fail CI on new findings only](cli.md#fail-ci-on-new-findings-only).
- **JL010** is now about `jnp.float64` silently giving `float32` when x64 is off. It skips files whose code refers to `jax_enable_x64`, unless only to turn it off, and its message says so. On three real JAX projects it goes from 20 findings to 7.
- **Fixed:** a file that starts with a byte order mark was treated as unparsable and never had findings.

## 0.6.0

**A setting of the wrong type is now an error.** `check`, `doc` and `score` exit with code 2 and name the file and key. Until now `strict-shapes = "no"` counted as true, and `ignore = "JL012"` ignored every rule. If your config holds such a value, the upgrade will tell you.

- **Settings:** a single string where a list is expected is a one-entry list (`ignore = "JL012"`), and an empty string is an empty list. Invalid TOML is reported with the file name instead of a traceback. In `per-file-ignores`, a glob set to `""` now ignores nothing; it used to ignore everything.
- **MCP:** `jaxlint_check` returns the error code `invalid_config` for such a file. The edit hook and the editor keep running and report no findings.
- **JL002 is retired** and never fires. It said that `@jax.jit` on a short helper can block fusion, but XLA inlines the nested call. Settings and inline comments that name it stay valid. See [Retired rules](rules.md#retired-rules) for what was and was not tested.
- **JL012** recognises a guarded divisor: `x + eps`, its square root, `jnp.maximum(x, eps)`, `jnp.clip(x, 1e-6)`, `jnp.where(ok, x, 1.0)` and nonzero constants, directly or through a name. Division by a plain variable still warns. A name that is reassigned to an unguarded value in a branch or loop now warns too.
- **JL021:** the rule that goes by names (`n_samples`, `n_boot`) skips chains (`state = step(state)`), loops that read a stopwatch, and spatial counts such as `n_reps_per_dim`.
- **JL023:** a shape read with `jnp.shape(x)` is not a device value, and `self.a, self.b = jnp.split(x, 2)` no longer marks every attribute of `self` as one.

On three real JAX projects, findings at default settings go from 102 to 61.

## 0.5.0

**`jaxlint check` now runs fewer rules by default.** To get the 0.4.5 rule set back, set `select = ["JL", "JL005", "JD", "JM"]`. If your CI relies on docstring findings, do this before you upgrade: without it they stop being reported and nothing fails.

- **Docstring and MathJax rules (`JD`, `JM`) are opt-in in `check`,** the editor, the MCP tool and the edit hook. They run with `--doc` or when `select` names them. `--no-doc` still works, and `jaxlint doc` and `check --no-perf` still run them. On three real JAX projects they were 97% of all findings.
- **JL005 (`.shape` in a kernel) is opt-in.** `strict-shapes = true` turns it on as an error, `JL005` in `select` as a warning. The prefix `JL` does not turn it on.
- **JL010** no longer flags a dtype comparison (`dtype == jnp.float64`) or an arm of a conditional that picks a precision (`jnp.float64 if x64 else jnp.float32`).
- **Fixed: `per-file-ignores` globs such as `"src/**"` and `"tests/**"` never matched** in `check`, because they were compared with absolute paths. They are now relative to the config file's directory. Findings you meant to ignore will disappear. In these globs `*` stays within one directory and `**` spans any number; globs that matched before still match.
- **Fixed: an unknown config key was ignored without a message.** `check`, `doc` and `score` now warn on stderr, for example for `per_file_ignores` (the key is `per-file-ignores`). The same goes for settings outside the `[jaxlint]` table and a misspelled `[tool.jaxlint]`. The exit code does not change. The `using-jaxlint` skill showed the wrong spelling.
- **Library:** `run_checks` and `diagnostics_for_python_source` follow the config too: `doc` and `mathjx` now default to `None` instead of `True`.
- **MCP:** `jaxlint_check` with `structured=true` lists those warnings in `meta.config_warnings`.
- **CI:** the findings diff runs with default settings, so it shows changes to the defaults.

## 0.4.5

- **JL024 (new, warning):** flags one `jax.random` key drawn from twice in a scope without a `split` or `fold_in` in between (the second draw, or a `split`, of a key already consumed), and a draw from one key on every pass of a loop. The draws are correlated, so the rule is a WARNING and not an error. The CLI still exits 0 on warnings, but a CI step that fails on any diagnostic, or on warnings, will now fail on existing code that reuses a key. To ignore it, add the rule to `ignore` in `[jaxlint]`, or per file under `[jaxlint.per-file-ignores]`, for example `"*tests/**" = ["JL024"]` (before 0.5.0 the leading `*` is needed). A deliberate reuse (common random numbers) can be silenced inline with `# jaxlint: ignore[JL024]`.
- **JL003:** A `for` loop over at most 16 items fixed in the source (`range(3)`, a literal tuple or list, `enumerate` or `zip` of those) is no longer an error.
- **CI:** New `corpus-diff` job on pull requests shows which jaxlint findings the PR adds or removes on three pinned real JAX projects (`scripts/corpus_diff.py`); the report goes to the job summary, and the job fails only if a run crashes. See [Contributing](contributing.md#findings-diff-on-pinned-real-code).
- **JL001:** Fires only when an existing array is scattered into with `.at[].set()` and the result is read back in the same expression or the next statement. Building a lookup array (for example an inverse permutation with `jnp.empty(n).at[order].set(...)`) and indexing it is no longer an error, and the message names the array instead of `'None'` ([#26](https://github.com/maraxen/jaxlint/issues/26)).
- **JL021:** Also flags restart loops (`n_inits`, `n_restarts`) and loops over PRNG keys, by iterating `jax.random.split` keys or indexing `keys[i]`. Loops that carry state between iterations, and layers built in `__init__`, are skipped ([#1](https://github.com/maraxen/jaxlint/issues/1)).
- **Skills:** `using-jax` says to check for an un-jitted `eqx.Module` call when a long loop runs out of GPU memory only after many iterations. The JL001 and JL002 descriptions in the skills now match the rules.

## 0.1.0a1

- **Pre-release (alpha):** **PEP 440** version **`0.1.0a1`** — first PyPI-oriented line still under **`Development Status :: 3 - Alpha`**. Use **`pip install --pre jaxlint`** or pin **`jaxlint==0.1.0a1`** until a stable **`0.1.0`**.
- **License:** jaxlint is distributed under the **MIT License** (see repository `LICENSE`).
- **Packaging / metadata:** PyPI runway — **`[project.urls]`**, Python **3.11** / **3.12** classifiers, **`Typing :: Typed`**, reconciled authors — semver reset to the **0.1.x** pre-release line.
- **Historical numbering:** Sections labeled **0.3.x**–**0.4.x** below document development history prior to the **0.1.x** public-metadata reset; treat them as archival changelog sections, not distinct PyPI lines unless that version was already published.
- **Library / CLI:** Default **`-j`** / **`run_checks(..., jobs=None)`** uses **`os.process_cpu_count()`** on Python **3.13+** and falls back to **`os.cpu_count()`** on **3.11** / **3.12** (avoids **`AttributeError`** in CI and on older runtimes).
- **Docs:** Sphinx **linkcheck** ignores the **OASIS SARIF** spec URL (often returns **403** to automated clients).

## 0.4.1

- **SARIF:** Each run includes **`tool.driver.rules`**: one **reportingDescriptor** per **distinct** `ruleId` in **`results`**, ordered by first occurrence in **`Diagnostic.sort_key()`** order. Known ids use the built-in catalogue (**`shortDescription`**, **`defaultConfiguration.level`** = default rule severity). Unknown ids use **`shortDescription`** `"Unknown or custom rule"` and omit **`defaultConfiguration`**. Every **`result`** sets **`ruleIndex`** into that **`rules`** array. **`results[].level`** stays the **effective** severity (after **`severity-overrides`** and related logic); descriptor defaults document the catalogue only.
- **Config:** Optional **`sarif-rule-docs-base`** (**HTTPS** URL string) under **`[jaxlint]`** or **`[tool.jaxlint]`**. When set, each rule descriptor gets **`helpUri`** = base (trailing slashes trimmed) + **`/`** + **`rule_id`**. Empty or non-HTTPS values are rejected at parse time. Programmatic SARIF must pass **`cfg`** into **`format_sarif`** / **`format_diagnostics`** for this (see [Library](library.md)).
- **Testing:** Tests marked **`needs_jax`** use **`pytest-timeout`** (**60s** per **test function** only — **`timeout_func_only`** in `pyproject.toml`; markers applied in **`tests/conftest.py`**).

## 0.4.0

- **CLI:** **`--format rich`** now wraps diagnostics in a **panel** with a **severity summary** line (`error=` / `warning=` / `info=` counts), configurable **width** via **`COLUMNS`**, terminal size when interactive, or **120** columns when stdout is not a TTY. **Location** may use **OSC 8** `file:` hyperlinks when stdout is a TTY and **`NO_COLOR`** is unset (plain text when piped or when colors are off). See [CLI](cli.md).

## 0.3.2

- **LSP:** Server-side debounce and cancellation for **`textDocument/didChange`**: environment variable **`JAXLINT_LSP_DEBOUNCE_MS`** (default **200** ms; **`0`** disables debounce and restores the previous immediate, sequential behaviour). Per-file **canonical URI** state: cancel prior debounced **asyncio** work, **generation** guard so superseded runs do not publish, **`didClose`** invalidation and **empty** diagnostics, live buffer read in the **thread worker** after debounce. See [Language server](lsp.md).

## Unreleased

- **Dev / CI:** **[Astral ty](https://docs.astral.sh/ty/)** — dev dependency, **`[tool.ty]`** in **`pyproject.toml`**, and **`lint-test`** runs **`uv run ty check --output-format github`** on first-party **`src/`**; see [Contributing](contributing.md#static-typing-ty). Typing-only fixes: Griffe **`Docstring.parse`** style argument (`style.py`); explicit AST narrowing in **`scatter_gather.py`** (`_at_set_base`).
- **Docs / HLO:** [Goldens: mapping vs counts](hlo.md#goldens-mapping-vs-counts) explains **`get_operation_inventory`** vs **`get_source_mapping`** vs **`get_operations`**; [ADR 0001](adr/0001-hlo-diagnostics-feasibility.md) tracks Phase A feasibility before **`HLO*`** rules.
- **LSP (optional):** **`jaxlint[lsp]`** adds a **diagnostics-only** language server (**stdio**, **full** document sync, **`file://`** URIs only). Entrypoints: **`jaxlint-lsp`**, **`python -m jaxlint.lsp`**. Uses **`load_config(path.parent)`** and **`diagnostics_for_python_source`** (no disk cache in the server path). See [Language server](lsp.md).
- **Library:** **`diagnostics_for_python_source`** on **`jaxlint.core`** for path + source string (sorted diagnostics; cache-free).
- **CI:** PR **`lint-test`** syncs with **`--extra lsp`** / **`--extra mcp`** and runs **full pytest + coverage** (same gate as **main**).
- **Docs / roadmap:** LSP sprint notes (**`jaxlint-sprint-2026-11`**) table aligned with plan IDs (**L01–L06**); formal outcome review **APPROVE-with-nits** (2026-05-05, no blocking DoD gaps). **Open TODOs** for non-blocking LSP v1 nits were closed in **0.2.2** (see [Roadmap](roadmap.md)).
- **Performance / CLI:** Opt-in **disk cache** for **`jaxlint check`**: **`--cache-dir PATH`** and optional **`[tool.jaxlint] cache-dir`** (CLI wins when both are set). Cached entries are keyed by file identity (`mtime`/`size`), lint configuration fingerprint, and **`jaxlint` version**. Writes use atomic replace; POSIX uses **`flock`** on lock files next to cache blobs.
- **CLI:** Invalid **`--jobs` / `-j`** values (for example **`-j 0`**) on **`jaxlint check`** now exit with code **2** and a clear message instead of an uncaught traceback.
- **Docs:** Roadmap **Canonical hosted URLs** table plus refreshed **`linkcheck_ignore`** comments in `docs/conf.py` (**`curl -sI -L`**, **2026-05-06**); canonical RTD/GitHub URLs still **404**; next review **2026-10-01**.
- **Testing:** Golden StableHLO under [`tests/fixtures/hlo/`](https://github.com/maraxen/jaxlint/tree/main/tests/fixtures/hlo): outfeed / **`stablehlo.while`** **`audit_exported`** paths, plus **`add_constant_kernel`** / **`multiply_reshape_kernel`** inventory goldens (duck-typed fake exports; **`needs_jax`**). Merge-blocking **jax-hlo** CI installs **`jaxlint[hlo]`** and JAX.
- **CI:** On **pull requests**, the **`docs`** job runs only when **`docs/**`**, **`.readthedocs.yml`**, or **`README.md`** change; **`main`** / **`master`** pushes always run it (see workflow header comment for frozen globs).
- **CI:** The **`jax-hlo`** workflow pins **`jax==0.10.0`** and **`jaxlib==0.10.0`** after `uv sync` so **`needs_jax`** runs stay reproducible.
- **CLI:** `jaxlint check` and `jaxlint doc` accept **`--format rich`** (Rich table: severity, rule, location, message). Depends on explicit **`rich`** (see `pyproject.toml`).
- **Docs:** Added this changelog (per [roadmap steering](roadmap.md)).

## 0.3.1

- **Configuration:** Native **`[jaxlint]`** table in **`jaxlint.toml`** (recommended). Legacy **`[tool.jaxlint]`** remains valid in **`jaxlint.toml`**; **both sections in the same file** is a **load-time error**. **`pyproject.toml`** uses **`[tool.jaxlint]`** only — a top-level **`[jaxlint]`** table is rejected. **`jaxlint init`** emits **`[jaxlint]`**. Equivalent native vs legacy **`jaxlint.toml`** yields identical **`LintConfig`** (disk cache **`CACHE_FORMAT_VERSION`** unchanged).

## 0.3.0

- **Configuration:** Optional **`jaxlint.toml`** in each directory is preferred over **`pyproject.toml`** during upward discovery; both in the same directory is a **load-time error**. **`--config`** may point at a **`jaxlint.toml`** or **`pyproject.toml`** file (parse in place, no walk) or at a directory (walk). Relative **`cache-dir`** and other paths resolve against the **directory containing the loaded config file**.
- **Severity:** **`severity-overrides`** under **`[tool.jaxlint]`** (or **`[tool.jaxlint.severity-overrides]`**) maps rule patterns to **`error` / `warning` / `info`**. Overrides apply **after** sensors and **`rule_enabled`**, so they win over **JL005** **`strict-shapes`** promotions. Unknown override keys and invalid severities fail at **parse** time. Pattern matching matches **`select` / `ignore`** (`pattern_matches`).
- **Cache:** **`CACHE_FORMAT_VERSION`** bumped to **`2`**; canonical config fingerprint includes **`severity-overrides`** (sorted keys).
- **Exports:** SARIF and GitHub annotations JSON use **`Diagnostic.severity`** as emitted by the runner (post-overrides); no separate severity remap in formatters.
- **Docs / CLI:** Updated [configuration](configuration.md) and [CLI reference](cli.md); **`starter_toml_snippet()`** mentions **`severity-overrides`**.

## 0.2.3

- **MCP (agent-grade v1):** **`jaxlint_check`** accepts optional **`structured`** (JSON envelope **`jaxlint.mcp.v1`** with **`success`**, **`diagnostics`**, **`error`**, **`meta`** including **`elapsed_ms`** and **`paths_resolved`**), **`jobs`**, and **`cache_dir`** (path mode only; forwarded to **`run_checks`**). Default **`structured=false`** preserves legacy behaviour (diagnostic array JSON or **`error:`** strings). Source mode rejects **`jobs`** / **`cache_dir`** with **`unsupported_option`** when structured. Invalid **`jobs`** maps to **`invalid_argument`** (legacy **`error:`** + message).
- **MCP:** New **`jaxlint_capabilities`** tool — JSON document with **`schema_version`**, **`package_version`**, and registered tool metadata (**`MCP_TOOLS_REGISTRY`** single source of truth).
- **Tests / docs:** **`pytest -m mcp`** covers structured envelopes, option validation, and capabilities; README + roadmap sprint notes updated.

## 0.2.2

- **LSP:** Module-level **`pytest.mark.lsp`** on **`tests/test_lsp_convert.py`** and **`tests/test_diagnostics_for_python_source.py`**; PR CI runs **`uv run pytest -q -m lsp`**. Subprocess coverage for **`textDocument/didClose`** publishing **empty** diagnostics; **`docs/lsp.md`** documents the clear behaviour. **Contributing** documents the **`pytest -m lsp`** workflow. Roadmap **Open TODOs (LSP v1 reviewer nits)** checked off where satisfied (see [Roadmap](roadmap.md)).
- **MCP (preview):** Optional **`jaxlint[mcp]`** installs the official **`mcp`** SDK. Console script **`jaxlint-mcp`** and **`python -m jaxlint.mcp`** run a **stdio** FastMCP server exposing **`jaxlint_check`** (paths or in-memory `source` + `virtual_path`), **`jaxlint_rules`**, and **`jaxlint_version`**. Tests: **`pytest -q -m mcp`** (CI **`lint-test`** syncs **`--extra lsp --extra mcp`**).

## 0.2.1

- **Performance:** Single `read_text` + single `ast.parse` per file when both performance sensors and doc/MathJax checks run (`run_checks` combined path).
- **Library / CLI:** `run_checks(..., jobs=...)` with default `min(32, os.process_cpu_count() or 1)`; **`jobs=1`** serial; **`jobs>1`** uses a thread pool over files. **`jaxlint check`** exposes **`-j` / `--jobs`**. Return value is **`list[Diagnostic]` sorted by `Diagnostic.sort_key()`** (stable ordering contract).
- **Internals:** `ParsedPythonFile` / `load_parsed_python_file` in `jaxlint.core.parse_context`; perf sensors take `(tree, path)` (no internal parse).

## 0.2.0

Packaged release line aligned with the shipped CLI, rules engine, SARIF / compact / GitHub diagnostic formats, Sphinx docs (including API reference for `jaxlint.core`), and optional **`jaxlint[hlo]`** analysis with merge-blocking `needs_jax` coverage. See the **Shipped baseline** section in the [Roadmap](roadmap.md).
