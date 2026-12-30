---
title: 'JL024: PRNG key consumed twice'
description: New warning for one jax.random key drawn from twice in a function, or drawn from on every pass of a loop, without a new key in between.
status: draft
task_id: 261230_jl-corpus-keys
date: '261230'
backlog_ids: ''
adversarial_review: dsp_91c97c7de1db43e5
---

# JL024: PRNG key consumed twice

Source: backlog 7593. New sensor `src/jaxlint/core/sensors/key_reuse.py`. Severity WARNING. AST only, one function at a time.

## Problem

Drawing twice from one `jax.random` key gives correlated samples. JAX reports nothing by default. aminx does this in its
trainer: the diffusion timestep and the noise share a key (`src/aminx/training/trainer.py` 537-538 and 772-774).

## Evidence

A throwaway probe on 2026-12-30 ran a prototype over twelve source and test trees with about 760 `jax.random` draws.

| Result | Count |
|---|---|
| Keys passed as a plain name / inline call / subscript | 515 / 234 / 14 |
| Reuse in straight-line source code | 4 draws in 2 files, all real |
| Reuse in straight-line test code | 5, all real reuse, mostly harmless there |
| Draw from the same key on every pass of a loop | 1 in a test, real; plus 1 false alarm from a lambda parameter |
| Draw followed by `split` of the same key, or the reverse | 0 |

The pattern is rare, so the rule should be quiet. The code is one author's, so other code may differ.

## Definitions

- **Consuming call.** A call that resolves through the module's imports to `jax.random.split` or to a sampler in an
  explicit list (every public sampler in `jax.random`; the list is checked against the installed JAX in a `needs_jax`
  test). The key is the first positional argument or `key=`.
- **Not consuming.** `fold_in`, `PRNGKey`, `key`, `clone`, `key_data`, `wrap_key_data`, `key_impl`, and any function outside
  `jax.random`, even if it takes a key.
- **Tracked key.** A key passed as a plain name. Subscripts (`keys[0]`), attributes and inline calls are not tracked.
- **Scope.** Each function, lambda, class body and the module body is its own scope and starts with no consumed keys. A
  consuming call inside a nested scope never counts for the outer one. Default arguments, decorators and base classes are
  walked in the enclosing scope.

## Rule

Walk each scope in evaluation order with a state: for each name, the first consuming call since the name was last bound.
A statement turns a state into a next state, or into *unreachable* when control cannot go on.

- **R1, second use.** A consuming call that finds its key consumed by a *different* call is reported.
- **R2, every pass.** A consuming call that finds its key consumed by *itself* is reported. This only happens on the second
  walk of a loop.
- **Once per loop.** R2 is not reported when the call is reached only while `target == value`, where `target` is a target of
  the loop that repeats the call, the test is inside that loop, and the loop changes neither side. The test may be an `if`
  or its `else`, a conditional expression, `and`/`or`, a comprehension `if`, a `match` case or its guard, or an
  `if target != value: continue`. `value` is built from literals, names, attributes, `len` and arithmetic; `True`, `False`
  and `None` do not count. Two such branches that use one key are still reported by R1.
- **`finally`.** It runs on the states of a `break`, `continue` or `return` inside the statement, before they leave it.
- One report per call; the first reason found wins.

**Bindings** clear a name: assignment, annotated assignment with a value, augmented assignment, `for` target, `with ... as`,
`:=`, `import`, `def`, `class`, `except ... as`, `match` captures and `del`. Values are walked before targets are bound, so
in `key, sub = split(key)` the call is seen first. A bare annotation (`key: Array`) clears nothing.

**Joining.** The union of two states marks a name consumed if either does. Unreachable states are dropped.

- `return` and `raise`: unreachable. `break` and `continue`: unreachable here, and the state is handed to the enclosing loop.
- `if` and `match`: every branch starts from the state after the test; the result is the union of the branches. A `match`
  without a catch-all case, or an `if` without `else`, also contributes the state after the test.
- Conditional expression: the two arms are exclusive, like `if`. `and`, `or` and comparisons count as if all operands run.
- `try`: `else` follows the body; each handler starts from the state before the body. The result is the union of body with
  `else` and of every handler. `finally` is then walked from that union, or from the state before the `try` when the
  union is unreachable.
- `with`: items in order, then the body.

**Loops.** Walk the `while` test or bind the `for` target, then the body. The state at the end of the body, joined with the
`continue` states, is the *loop-back* state. If it is reachable, walk the test or target and the body once more from it;
this second walk finds R2. The state after the loop is the union of the loop-back state and the `break` states of both walks
(for `while`, after the test). The loop is assumed to run at least once. `else` is walked from the loop-back state. If the
state after the loop would be unreachable, use the state before the loop, because the loop may not run.

**Comprehensions.** The first iterable is walked once in the enclosing state. Then targets, conditions, later iterables and the
element (key and value for a dict) are walked twice, like a loop body. Targets are local: inside, those names start
unconsumed, and afterwards the outer names have their earlier state. Other names keep what the walk found.

## Messages

- R1: `PRNG key `subkey` was already used on line 506; the draws are correlated. Use jax.random.split.`
- R2: `PRNG key `key` is used on every pass of this loop; each pass draws the same values. Use split or fold_in.`
- Follow-up text: confirm with `jax.config.update("jax_debug_key_reuse", True)` and typed keys (`jax.random.key`). Deliberate
  reuse, such as common random numbers, is suppressed with `# jaxlint: ignore[JL024]`.

## Acceptance

1. Flagged, tested as exact (line, first-use line) pairs:
   - the shape of aminx's training step: draws in an `if`/`elif`, then two more after it (two reports, both naming the
     first draw), and its evaluation step (one report)
   - `split(key)` then `normal(key)`; `normal(key)` then `split(key)`; `split(key)` twice
   - `for _ in range(n): normal(key)`; the same with an inner loop that breaks at once; an inner loop that reuses a key
     made in the outer loop; `while uniform(key) > 0.5:`
   - `[normal(key) for _ in range(n)]`, `[x for x in xs if bernoulli(key)]`, `{i: normal(key) for i in r}`
   - `x = normal(key)` in a loop body that rebinds `key` only in one branch
   - `key=` form, and the imports `from jax import random`, `import jax.random as jr`, `from jax.random import normal`
2. Silent:
   - `key, sub = split(key)` before each draw, in and out of a loop; a draw from `sub` before
     and after a loop that only rebinds it (if the loop also draws from `sub`, the later draw is real reuse)
   - `if c: normal(key)` / `else: uniform(key)`; `if c: return normal(key)` then `uniform(key)`; nested `if`/`else` that both
     return, then a draw; `normal(key) if c else uniform(key)`
   - in a loop: `if c: return normal(key)`; `if c: x = normal(key); break`; a body that always returns
   - two lambdas or functions with a parameter of the same name; `[normal(key) for key in split(root)]` then `normal(key)`
   - `fold_in(key, 0)` and `fold_in(key, 1)`; `for k in split(key, n): normal(k)`; `keys[0]` then `keys[1]`
   - `np.random.normal(key)`; `model(x, key=key)` then `normal(key)`
   - `try: return normal(key)` / `except E: return uniform(key)`
3. One snippet per `ast.stmt` subclass of the running interpreter runs without a crash; the test fails if a subclass has no
   snippet.
4. The sampler list plus `split` equals the public functions of `jax.random` whose first parameter is `key`, minus `fold_in` and
   `clone` (a `needs_jax` test).
5. The findings diff over the pinned corpus lists every new finding, and each is read. Wrong means that no path through
   the code consumes the same key value twice; deliberate reuse counts as right. More than 20% wrong stops the rule.
6. Fixtures, `docs/rules.md`, the rule catalogue, follow-up text, changelog and the `using-jax` and `using-jaxlint` skills are
   updated, and `agent_plugin.json` regenerated.

## Known limits

Keys consumed by helper functions, keys captured by a nested function or lambda, and keys held in attributes or indexed
arrays are not tracked. A key consumed only under two conditions that never hold together is reported.
Once per loop assumes distinct items: `for k in ["a", "a"]: if k == "a": draw(key)` is missed. A `while` loop with a counter
test (`if i == 0:`) and a one-pass loop (`range(1)`) are reported.

## Revision log

- 2026-12-30: first draft.
- 2026-12-30: adversarial review (`dsp_91c97c7de1db43e5`, not_ready: 1 blocking, 8 warnings, 3 suggestions). All twelve
  accepted. The loop rule is now a second walk of the body instead of a list of exemptions, and joins, `try`,
  comprehension scope and the acceptance tests are defined.
- 2026-12-30: measured on the pinned corpus: 4 findings, of which 1 was wrong in practice (25%, over the 20% limit):
  aminx `src/aminx/host/runner.py` line 2962, a `split` that runs only when the loop's feature name equals one constant. Added
  the once-per-loop rule and measured again; see the PR for the result.
- 2026-12-30: code review of the branch. The once-per-loop rule was rewritten (guards outside the loop and changed names were
  accepted, several once-only forms were not) and `finally` now sees jump states.
