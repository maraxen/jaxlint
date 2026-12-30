---
title: 'Sprint: quiet defaults and settings that work'
description: Sprint plan for backlog 7644, 7645 and 7646, ending in one PR and release 0.5.0.
status: draft
task_id: 261230_jl-quiet-defaults
date: '261230'
sprint: ''
backlog_ids: '7644, 7645, 7646'
---

# Sprint: quiet defaults and settings that work

**Goal.** `jaxlint check` with no settings reports JAX problems and little else, and a setting a project writes either works
or says that it does not. One PR against `main`, then 0.5.0 (defaults change).

## Measured starting point (0.4.5, pinned corpus: aminx, prolix, xtrax, default settings)

| Fact | Status |
|---|---|
| 9,473 findings: JD 9,196, JL010 121, JL005 64, all others 92 | verified |
| JL010: 84 are dtype comparisons, 17 are an arm of a conditional that picks a precision, 20 other | verified, classified by AST |
| JL005: 9 sampled, all ordinary static shape reads | sample only |
| An unknown config key gives no message | verified |
| `"src/**"` in `per-file-ignores` does not match; `"*src/**"` does (paths are absolute) | verified |
| `check`, the MCP tool, the LSP server and the edit hook all run doc rules by default | verified in code |

## Steps (one branch, in this order)

1. **7646, settings.** First, because step 2 depends on `select` behaving.
   - Unknown key: a warning on stderr with the key, the file and the closest valid key. Exit code and stdout do not change.
     Not an error, so existing projects keep running.
   - `per-file-ignores`: match the path relative to the config file's directory, and still match the absolute path.
   - The disk cache must not return results from before a changed ignore; test it.
   - Correct `docs/configuration.md` and the wrong example in the 0.4.5 changelog entry.
2. **7644, defaults.**
   - `--doc/--no-doc`, unset by default. Unset means on only when `select` names JD or JM (prefix or full id).
   - The rule lives in one place in `core`, so the MCP tool, LSP server and edit hook follow it. `jaxlint doc` is unchanged.
   - JL005 runs only with `strict-shapes = true` or when `select` contains `JL005` exactly.
3. **7645, JL010.** Silent in comparisons (also inside a tuple or list) and as an arm of a conditional expression.
4. **Findings diff.** Drop `--no-doc` from `scripts/corpus_diff.py`, so the docstring change is visible and later
   changes to defaults are too. Read every remaining JL010 finding.
5. **Review and release prep.** Independent review of the branch, fixes, changelog with a short "how to get the old behaviour
   back" section, version 0.5.0, skills and `agent_plugin.json` regenerated, PR.

## Expected result

About 110 findings on the corpus instead of 9,473: JL010 121 to about 20, JL005 64 to 0, JD and JM to 0, every other rule
unchanged. Any other change in the diff is a defect.

## Risks

- Projects that gate CI on docstring rules through the defaults lose them silently. The changelog says so first, and
  `select = ["JL", "JD", "JM"]` restores them.
- Relative globs that never matched start to work, so some findings disappear. That is what those projects asked for.
- An unknown-key warning could disturb tools that read stderr. JSON stays on stdout only; test it.

## Not in scope

Backlog 7595 (deferred with its measurement), debts 2275 and 2277, baselines and changed-lines mode, and any change to
other projects' config files.

## Owner decisions

2026-12-30: cut noise; docstring rules off unless asked for; JL005 opt-in only; defer 7595. Merge and tag stay with the owner.
