---
title: "Sprint: CI gating and JL010"
description: "Let projects fail CI on warnings and on new findings only; make JL010 about float64 silently becoming float32. Release 0.7.0."
category: plans
task_id: 261230_jl-ci-gating
status: implemented
---

# Sprint: CI gating and JL010 (0.7.0)

One branch (`sprint/261230-jl-ci-gating`), one PR against `main`. Merging and releasing are the owner's decision.

## Why

- Only an error makes `jaxlint check` exit 1 (`cli/main.py:123`). JL010, JL012 and JL024 are warnings, so they can never fail CI. *Verified.*
- There is no way to accept existing findings and fail only on new ones. *Verified: `check` has no such option.*
- JL010 is 20 of the 61 findings left on aminx, prolix and xtrax. 16 are in files that mention the x64 setting. *Verified by a text search; the rule will look at code, so the count may differ a little.*
- With x64 off, `x.astype(jnp.float64)` gives float32. aminx `joint_decode.py:143` needs float64 and never checks the setting. *Default confirmed from JAX's documented behaviour; a test will pin it.*

## Work

1. **`--fail-on`**: `error` (default), `warning`, `info`, `never`; also a `fail-on` setting. Applies to `check` and `doc`. An unknown value exits 2.
2. **Baseline**
   - `--write-baseline FILE` records the current findings; `--baseline FILE` (or a `baseline` setting) hides those and reports the rest.
   - An entry is the rule, the path relative to the baseline file, the enclosing function or class, the text of the statement, and a count. Line numbers are not used, so moving code does not bring a finding back; a second identical statement does get reported. (The first version used only the first line; review showed that one docstring finding could then hide another.)
   - A missing, broken or newer-format file exits 2. Entries that no longer match are counted in one line on stderr.
   - Hidden findings are counted on stderr, never in the JSON or SARIF output.
   - Order: rules and inline ignores first, then the baseline, then `--fail-on`.
3. **JL010**: silent in a file whose code refers to the x64 setting (`jax_enable_x64`, `enable_x64`, `JAX_ENABLE_X64`), but not for a comment or docstring. New message: float64 becomes float32 unless x64 is on.
4. **Docs**: configuration page, rules page, CI recipe, `using-jaxlint` skill, changelog, version 0.7.0.

## Checks

- Tests for each item, including: defaults unchanged from 0.6.0; code moved; line edited; duplicate finding; paths with a different working directory; `--jobs 1` and parallel give the same result; a JAX test that pins the float32 fallback.
- Findings diff on the three projects: 13 JL010 gone (20 to 7; the plan expected about 4, but one file mentions x64 only in a docstring), none new, all other rules unchanged. The two `joint_decode.py` findings stay.
- Try it for real: baseline aminx, confirm exit 0 with `--fail-on warning`, add a bad line to a scratch copy, confirm exit 1.
- One independent review before asking about the merge.

## Not in this sprint

- **Rules seeing functions traced by a call (7595)**: tried again. It adds 107 JL012 and 15 JL003 findings on the three projects and no JL004. The JL003 ones look like loops that unroll at trace time. Stays deferred.
- **NaN gradients through `jnp.where`**: the hazard is real (confirmed in JAX), but no clear case turned up in the three projects.
- **`jnp.zeros(3, dtype=jnp.float64)`**: JL010 already ignores dtype keywords and will keep doing so, although the same fallback applies.
- **x64 turned on in another file**: not seen by a one-file check. The docs will say so.
- **Edit hook and MCP server**: no baseline support yet.

## Closed while planning

Debts 2275 and 2277 and GitHub issue #1, by the owner's decision.
