---
title: Sprint plan - settings that fail loudly, findings you can trust
category: plans
task_id: 261230_jl-trusted-findings
status: proposed
date: 2026-12-30
---

# Settings that fail loudly, findings you can trust

Goal: a wrongly typed setting never changes the result silently, and the rules that are often wrong stop being wrong.
One branch, one PR against `main`, then release 0.6.0 (a rule is retired). Merge and release are the owner's decisions.

## What we know

Verified by running 0.5.0:

- `ignore = "JL012"` is split into letters; `J` matches every rule, so nothing is reported. `select = "JD"` runs the JL rules.
- `strict-shapes = "no"` counts as true. `per-file-ignores = ["x"]` and `rubric-threshold = "a"` end in a traceback.
- 102 findings on aminx, prolix and xtrax (`src`): JL002 30, JL023 29, JL010 20, JL012 11, JL021 6, JL024 3, JL020 2, JL003 1.
- JL002: on CPU (JAX 0.10.0), a jitted helper inside a jitted function compiled to the same number of fusions in four cases (two calls, scan, grad, vmap), with no call left. Operations were identical in three; grad differed by one multiply. Median run time was within 4% in the two cases timed. This was a throwaway check.

Read in source, not exhaustively: no real problem seen among the JL012 findings; at least 4 of 29 JL023 and 4 of 6 JL021 findings look wrong.

Unverified: JL002 on a GPU.

## Steps

1. **Typed settings (P1, backlog 7654).** A string where a list of strings is expected counts as one entry, as `per-file-ignores` values already do. Any other wrong type is an error that names the file, key and expected type: exit code 2, no traceback. The language server and edit hook must not crash on it.
2. **Retire JL002 (P2, backlog 7655).** First repeat the compile check as a tracked script with a bathos sidecar committed before the run, with the outcome that would stop the retirement stated in it. Then the sensor goes; the id stays valid in `select`, `ignore`, `severity-overrides`, `per-file-ignores` and inline ignores. `jaxlint rules`, the docs and the `using-jax` and `using-jaxlint` skills drop the advice.
3. **JL012 guards (P2, backlog 7656).** Silent when the divisor is a sum with a positive constant or a name for a small constant such as `eps`, a square root of such a sum, a `jnp.where` with a nonzero constant arm, or `jnp.maximum`/`jnp.clip` with a positive bound. A name is followed to its assignment in the same function. Division by a plain variable still warns.
4. **JL021 and JL023 (P2, backlog 7656).** JL021's name rule skips loops that carry state or time themselves, and names that count spatial copies (`n_reps_per_dim`). JL023 skips values taken from `.shape`, scalar settings on `config` objects, and SciPy results. Each fix gets a fixture for the wrong finding and one for a nearby real finding that must stay.
5. **Findings diff.** Read every finding that disappears. A real problem that disappears is a defect. JL003, JL010, JL020 and JL024 must not change.
6. **Independent review, changelog, 0.6.0, PR.**

Expected on the corpus: 102 to about 60. JL002 30 to 0, JL012 11 to about 5, JL021 6 to about 3, JL023 29 to about 25.

## Not in this sprint

- Debt 2277 (more loops that should be batched): after JL021 is precise.
- Debt 2275 (scan on inference-only paths): its reason was not reproduced.
- Backlog 7595 (functions traced by a call): deferred with numbers.

## Outcome (2026-12-30)

- **JL002.** The registered check recorded `instrument_failed` three times. The first control did not block fusion; after that was fixed, identical code still timed 22-26% apart on a loaded machine. Structure: 0 of 9 cases changed in all three runs, and the new control was detected in 9 of 9 (runs 2 and 3). An unregistered comparison found the same operations in 8 of 9 cases; `grad` has one extra multiply. The owner was shown this and chose to retire the rule on the structural evidence.
- **Corpus.** 102 findings to 61. Eleven besides JL002 disappeared; each was read and was wrong.
- **JL023, `xtrax/testing/lanes.py:574`** stays flagged. The plan called it a SciPy result, but the file imports `jax.scipy.stats`, so it does sync every iteration.
