---
title: Sprint 7 - precision of JL021 and JL023
description: Measure on real findings, then fix the causes the numbers show.
task_id: 270101_jl-loop-precision
status: active
---

Backlog 7726. Owner chose "Measure, then fix" on 2027-01-01.

1. Sweep the local JAX projects with the merged jaxlint; sample 30 findings per rule
   (`scripts/experiments/loop_rule_precision.py sample`, seed 270101).
2. Two independent judges label every item with the rubric in the sidecar; rule on disagreements.
3. `bth run` the `score` step; the sidecar's outcomes decide what gets fixed.
4. Fix each wrong cause seen 3 or more times that the AST can detect. Gate: after the fixes, no
   sampled finding ruled "right" may disappear.
5. One pull request. Merging and releasing need the owner's approval.

Samples and labels quote other projects and stay in `.praxia/tmp/`, never committed.
