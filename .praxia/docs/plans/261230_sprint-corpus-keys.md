---
title: 'Sprint: findings diff in CI, PRNG key reuse, static loops'
description: Sprint plan for backlog 7594, 7593 and the static-loop half of 7595, ending in one PR and the next release.
status: draft
task_id: 261230_jl-corpus-keys
date: '261230'
sprint: ''
backlog_ids: ''
---

# Sprint: findings diff in CI, PRNG key reuse, static loops

Task `261230_jl-corpus-keys`, branch `sprint/261230-jl-corpus-keys`, from main `3786d17`. Scope chosen by the owner on
2026-12-30. Delivery: one PR against main, then a release. Merging and tagging are the owner's decisions.

## Order

| Step | Backlog | Work | Depends on |
|---|---|---|---|
| 1 | 7594 | Findings diff over real code, as a script and a CI job | none |
| 2 | 7639 | JL003 stops reporting errors on short fixed loops | 1, to show its effect |
| 3 | 7593 | New rule: one PRNG key consumed twice | 1; spec and adversarial review before code |
| 4 | none | Code review, changelog, version bump, PR | 1 to 3 |

Out of scope: the shared traced-function resolver (7595), debt 2275, and the rest of GitHub #1.

## Facts checked

| Fact | Status |
|---|---|
| Corpus pins: aminx `75df276d22379a576f9c3b2fc93ad4c288dacaf9`, prolix `58cc48ff39307ceec770ecb9c0fe2f4f6eaf3229`, xtrax `02bacb51a163fe01627d1b4d33d26858b23168ba` | verified: public, default-branch heads on 2026-12-30 |
| About 735 source files; 28 to 40 s per project with docstring rules off, all three at once | verified locally on nearby commits |
| No single rule dominates the time; `--jobs` uses threads | timing verified on 60 files; that threads give little speed-up is inferred, not measured |
| JL003 findings on the pinned corpus: 4. Three are `range(3)` or `range(4)`; one loops over a static sequence in prolix | verified by step 1 (first counted as 3 on an older prolix checkout) |
| Several tests and fixtures use `range(3)` as the JL003 trigger | verified; step 2 must change them |
| aminx reuses one key at `trainer.py` 537-538 and 772-774 | verified by reading; true positives for step 3 |

## Step 1: findings diff (7594)

- `scripts/corpus_diff.py` takes two jaxlint source trees and a pin file `scripts/corpus.toml` (repo, SHA, path). It
  runs each project in its own process with `--no-doc --format json` and prints added and removed findings per rule.
- Match findings by rule, path, line and message. The corpus is pinned, so lines do not move.
- CI job on pull requests: base versus head, written to the job summary. It reports and does not block, except when a
  run crashes. Read-only token; no PR comment.
- Labels: `scripts/corpus_labels.toml` marks a small sample per rule as right or wrong, so precision can be stated.
  Labels come from reading the code, and the owner checks them.
- Done when: a sensor change shows its diff; no change prints "no differences"; job time is recorded and under 3 minutes.

## Step 2: static loops in JL003 (7639)

- Exempt a `for` over `range` with constant integers and at most 16 iterations, over a literal tuple or list of at most
  16 items, or over `enumerate` or `zip` of those. The limit is a proposal: longer unrolls cost compile time.
- `while` loops, unknown bounds and longer ranges stay errors.
- Done when: the diff shows exactly the 3 corpus findings removed and nothing else.

## Step 3: key reuse (7593)

- Proposed id JL024, severity WARNING. To settle in the spec: id, severity, which `jax.random` calls consume a key, and
  how branches, loops and early returns are followed.
- Flag one key name passed to two consuming calls in one scope, with no rebinding between them. Also consider a key made
  outside a loop and consumed inside it without `split` or `fold_in`.
- Not flagged: exclusive branches, separate lambdas or functions that reuse a parameter name, keys that only go through
  `split` or `fold_in`, `keys[i]`.
- Reuse the read-before-set walk in `replicate_loops.py` where it fits; move it to a shared module if both need it.
- Done when: both aminx sites are flagged, every other new corpus finding has been read, and at most 20% are wrong.

## Risks

- The corpus is one author's style, so a clean diff does not prove precision on other code.
- A new warning can fail users' CI. The changelog must say so.
