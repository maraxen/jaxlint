# jaxlint rule catalogue

Configure rules via **`[jaxlint]`** / **`[tool.jaxlint]`** (see [configuration.md](configuration.md)). Use `jaxlint rules` for the authoritative list bundled with your install.

## Summary table

| ID | Severity | When it fires | Example fixture |
|----|----------|----------------|----------------|
| JL001 | error | `.at[].set()` on an existing array, read by subscript in the immediately next statement (or the same expression) | `tests/fixtures/jl001_scatter_gather.py` |
| JL003 | error | Python `for`/`while` inside `@jax.jit` / `@jax.grad` | `tests/fixtures/jl003_loop_kernel.py` |
| JL004 | error | `print`/`open`-style side effects in a kernel | `tests/fixtures/jl004_side_effect.py` |
| JL005 | off / error* | `.shape` / `jnp.shape` inside kernel; off by default, *an error with `strict-shapes`, a warning when `select` names `JL005` | `tests/fixtures/jl005_shape_in_kernel.py` |
| JL010 | warning | `jnp.float64` in a file that never refers to `jax_enable_x64` | `tests/fixtures/jl010_float64.py` |
| JL011 | warning | `ShardingSpec` usage | `tests/fixtures/jl011_sharding_spec.py` |
| JL012 | warning | `/` in a JIT kernel by a divisor with no guard against zero | `tests/fixtures/jl012_div_jit.py` |
| JL020 | info | Host `for` loop calls a jitted fn or `jnp` op per element and collects results | `tests/fixtures/jl020_host_loop_jitted.py` |
| JL023 | info | Device value forced to host (`.item()`, `float(x)`, `np.asarray`, `block_until_ready`, ...) inside a host loop; `src/` by default | `tests/fixtures/src/jl023_per_iteration_sync.py` |
| JL022 | warning | jit-family wrap of a fresh lambda/partial/def inside a loop | `tests/fixtures/jl022_fresh_jit_in_loop.py` |
| JL021 | info | Host loop over replicates, resamples, restarts or PRNG keys; batch the replicate axis | `tests/fixtures/jl021_bootstrap_loop.py` |
| JL024 | warning | One `jax.random` key drawn from twice in a scope (second draw or split of a consumed key), or drawn from on every pass of a loop, without a split or fold_in between | `tests/fixtures/jl024_key_reuse.py` |
| JD001 | error | Public function/class missing docstring | `tests/fixtures/jd001_missing_docstring.py` |
| JD002 | error | Missing required doc section (`required-sections`) | `tests/fixtures/jd002_missing_parameters.py` |
| JD003 | warning | Section order disagrees with `section-order` | `tests/fixtures/jd003_section_order.py` |
| JD004 | warning | Parameters in signature vs Parameters block mismatch | `tests/fixtures/jd004_param_mismatch.py` |
| JD005 | warning | Return annotation without Returns section | `tests/fixtures/jd005_no_returns_section.py` |
| JM001 | error | Unbalanced `$`/`$$` (outside fenced code) | `tests/fixtures/jm001_bad_math.py` |
| JM002 | error | Malformed LaTeX/MathJax structure | `tests/fixtures/jm002_bad_latex.py` |
| JM003 | warning | Large `$$` math block with little prose | `tests/fixtures/jm003_large_math.py` |

## Suppressing a diagnostic inline

Add a comment on the line a diagnostic is reported on:

```python
for i in range(100):  # jaxlint: ignore[JL003]
    x = x + i
y = x / 2  # jaxlint: ignore[JL012]
z = x / 3  # jaxlint: ignore            (bare: all rules on this line)
```

- `# noqa: JL012` works too, alone or in a list (`# noqa: E501, JL012`). A bare `# noqa` does not silence jaxlint.
- Rule IDs are case-sensitive; whitespace inside the brackets is ignored.
- Only the reported line is affected. A comment on the `def` line does not silence a loop on a later line.
- Unknown IDs are ignored silently.
- Comments are found with `tokenize`, so `# jaxlint: ignore` inside a string literal has no effect.
- The filter runs for the CLI, the LSP, the MCP server and `run_checks`, and the disk cache is keyed on file content, so an added comment takes effect immediately.

## Detailed descriptions

| ID | Description |
|----|-------------|
| JL001 | Scatter+gather anti-pattern: `.at[].set()` on an existing array (a name or attribute such as `self.h`, not a call like `jnp.empty(n)` or a subscripted base), then an immediate subscript read of the result in the next statement (for a compound statement, its header) or the same expression. An index that only adds axes (`[None]`, `[..., None]`) is not a read. |
| JL003 | Python `for`/`while` traced inside JAX transforms without `scan`/structured loops. A `for` over at most 16 items fixed in the source (`range(3)`, a literal tuple or list, `enumerate` or `zip` of those) is not flagged; it unrolls at trace time. Neither is a `range` over an array's number of axes (`range(x.ndim)`, `range(len(x.shape) - 1)`). Each loop is judged alone, so nested short loops can still unroll to many steps. |
| JL004 | Side effects (`print`, `open`, …) referenced inside kernels. |
| JL005 | Shape introspection (`x.shape`, `jnp.shape`) can break shape polymorphism. Off by default, because under `jit` a shape is static and reading it is normal; turn it on for code exported with symbolic shapes. |
| JL010 | JAX turns `jnp.float64` into `float32` unless `jax_enable_x64` is on, with only a warning at run time, so code that needs the precision does not get it. A file whose code refers to that setting is skipped, unless it only turns it off with a literal such as `False` or `"0"`; a comment or docstring does not count, and x64 turned on in another file is not seen. With x64 on, `float64` doubles memory and slows many GPU kernels. Comparing a dtype (`dtype == jnp.float64`) and choosing one (`jnp.float64 if x64 else jnp.float32`) are not flagged. |
| JL011 | `ShardingSpec` is legacy; prefer `NamedSharding` with an explicit mesh. |
| JL012 | Division by zero gives `inf` or NaN. Not flagged when the divisor is a nonzero constant or is guarded: `x + eps` (a positive constant, or a name such as `eps`), its square root, `jnp.maximum(x, 1.0)`, `jnp.clip(x, 1e-6)`, or `jnp.where(ok, x, 1.0)`. A name is followed to its assignments. Nor is division by a size (`x.shape[0]`, `x.size`, `len(x)`, or a name unpacked from `x.shape`), or `jnp.ones(n) / n` (also `full` and `eye`). Any `.size` or `len()` is trusted, so check the empty case yourself. Division by a plain variable is flagged, because nothing in the source rules out zero. |
| JL020 | Host loop dispatches a jitted function or `jnp` op per element and collects results; batch with `jax.vmap`. Local jit names only; loops with carries or timing calls are exempt. |
| JL023 | Each iteration of a host-side loop blocks on a device-to-host transfer. Keep values on device and transfer once after the loop. Benchmark loops that time with `time.perf_counter` / `timeit` are skipped, and so are shapes and dtypes (`jnp.shape(x)`). So are transfers that cannot move out of the loop: a value that is itself tested by a `while`, or by an `if` in the innermost loop that leaves the loop or picks a value it goes on to use; an `int` used as an index, `range` bound or `random.Random` seed; and a chunk written into a slice, or appended in a `range(start, stop, step)` loop. Elements of an array made before the loop are still flagged. |
| JL022 | A jit-family wrap (`jax.jit`, `eqx.filter_jit`, ...) of a callable created per iteration (lambda, `partial`, nested `def`) retraces every iteration. Fires only when the callable depends on nothing loop-varying. |
| JL024 | A `jax.random` key (a plain name) is passed to `jax.random.split` or to a sampler after a previous split or sampler already consumed it in the same scope, or to either of them on every pass of a loop, with no rebinding in between. Each function, lambda, class body and the module body is its own scope. `fold_in`, `key`, `clone` and non-`jax.random` functions do not count, and neither does a draw that a loop reaches only while its target equals one fixed value (`if i == 0:`, `if name != "a": continue`); the items are assumed to be distinct. Deliberate reuse, such as common random numbers, is suppressed with `# jaxlint: ignore[JL024]`. Confirm at run time with `jax_debug_key_reuse` on typed keys. |
| JL021 | Host-side loop over replicates/resamples (bootstrap, permutation, seeds) that accumulates per-iteration results; batch the replicate axis (`jax.vmap` / batched NumPy) and confirm with `xtrax profile`. Three further signals: restart loops (`n_init`, `n_inits`, `n_restarts`, not `n_initial`); loops over `jax.random.split` keys (directly, inline, or as an argument of `enumerate`/`zip`); `range(...)` loops with `keys[i]` in a call argument, where `keys` is split-derived or a `keys`/`subkeys`/`*_keys` parameter in a module that imports JAX. A loop found by its name is skipped when it reads a stopwatch (`time.perf_counter`, `timeit`), counts spatial copies (`n_reps_per_dim`), or is a chain (`state = step(state)`). Restart and key loops are skipped when they carry state: an iteration reads a name before setting it, and the body sets that name, or it reads an array at an index it does not store (`x[i + 1] = f(keys[i], x[i])`). Advancing a key with `split` or `fold_in`, a running total read only after the loop, and `if loss < best: best = loss` do not count; `best = min(best, loss)` does, so that loop is not flagged. Key loops are skipped inside `__init__` and `__post_init__`. Loops in JIT or GRAD kernels are always skipped. |
| JD001 | Public API should document intent; private names (`_*`) ignored except dunders. |
| JD002 | Enforces `required-sections`, including special cases like Pseudocode/Hardware Notes. |
| JD003 | Parsed section kinds appear out of the configured canonical order (`section-order`). |
| JD004 | Doc parameters must mirror the callable signature (minus `self`/`cls`). |
| JD005 | Annotated returns should document the returned value/object. |
| JM001 | Stray `$`/`$$` delimiters confuse MathJax renderers and readers. |
| JM002 | Structural LaTeX issues (balanced braces/environments/macros such as `\frac`). |
| JM003 | Very large display math compared to explanatory prose hurts readability/scannability. |

## Retired rules

A retired rule never fires. Its ID stays valid in the config and in inline comments, so nothing breaks when you upgrade.

| ID | Retired in | Why |
|----|------------|-----|
| JL002 | 0.6.0 | It said that `@jax.jit` on a short helper can block fusion. It does not: XLA inlines the nested call. On CPU (JAX 0.10.0), nine kinds of caller compiled to the same number of fusions and calls with and without the inner `jit`, while a call that XLA was told not to inline did split the fusion (`scripts/experiments/jl002_nested_jit.py`). The timing half of that check was inconclusive on a busy machine, and GPU was not tested. |
