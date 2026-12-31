"""Stable rule catalogue for `jaxlint rules` and documentation."""

from __future__ import annotations

from jaxlint.core.diagnostic import Severity

# (rule_id, severity, short description)
RULES: list[tuple[str, Severity, str]] = [
    ("JL001", Severity.ERROR, "Scatter+gather anti-pattern: `.at[].set()` result immediately subscripted."),
    (
        "JL003",
        Severity.ERROR,
        "Python `for`/`while` inside a `@jax.jit` or `@jax.grad` function, except a `for` over at most 16 items fixed in the source.",
    ),
    ("JL004", Severity.ERROR, "Side effect (`print`/`open`) inside a JAX kernel."),
    (
        "JL005",
        Severity.WARNING,
        "`.shape` / `jnp.shape` inside a JAX kernel — can break shape polymorphism (off by default; strict-shapes = true or select JL005).",
    ),
    ("JL010", Severity.WARNING, "`jnp.float64` gives float32 unless x64 is on, and the file never refers to `jax_enable_x64`."),
    ("JL011", Severity.WARNING, "`ShardingSpec` — prefer NamedSharding + Mesh."),
    ("JL012", Severity.WARNING, "Division `/` in JIT kernel — consider safe reciprocal if divisor may be zero."),
    ("JL020", Severity.INFO, "Host loop calls a jitted fn or jnp op per element and collects results (batch with jax.vmap)."),
    ("JL022", Severity.WARNING, "jit-family wrap of a fresh callable inside a loop (retraces every iteration)."),
    ("JD001", Severity.ERROR, "Public function or class has no docstring."),
    ("JD002", Severity.ERROR, "Docstring missing required section."),
    ("JD003", Severity.WARNING, "Section order does not match canonical order for style."),
    ("JD004", Severity.WARNING, "Docstring Parameters do not cover all function arguments."),
    ("JD005", Severity.WARNING, "Function has return annotation but docstring lacks Returns section."),
    ("JM001", Severity.ERROR, "Math delimiter imbalance or invalid $/$$ pairing (outside code fences)."),
    ("JM002", Severity.ERROR, "Malformed LaTeX structure in MathJax region."),
    ("JL021", Severity.INFO, "Host loop over replicates/resamples — batch the replicate axis."),
    ("JM003", Severity.WARNING, "Large math block with little surrounding prose."),
    ("JL023", Severity.INFO, "Per-iteration host sync on a device value inside a host loop (src/ by default)."),
    (
        "JL024",
        Severity.WARNING,
        "PRNG key consumed twice: a `jax.random` draw from a key already used, or a draw from one key on every pass of a loop, without a split or fold_in between.",
    ),
]

# rule_id -> what to do after the rule fires. Host-side rules name a measurement step:
# a static suspect is confirmed or cleared by `xtrax profile` (spec 261016, Workstream 1).
# Emitted as SARIF ``help`` text; rules without an entry carry no followup.
RULE_FOLLOWUPS: dict[str, str] = {
    "JL024": (
        "Confirm at run time with `jax.config.update(\"jax_debug_key_reuse\", True)` on typed "
        "keys (`jax.random.key`). Deliberate reuse, such as common random numbers, is suppressed "
        "with `# jaxlint: ignore[JL024]`."
    ),
    "JL020": "Confirm with `xtrax profile <entrypoint> --scale-axis <loop axis>`: exec/element >= 0.5 is the host-loop signature (calibrated on CPU: host loops >= 3.0, batched <= 0.13). Fix with jax.vmap (or xtrax ChunkedMap for memory-bounded batches) and test batched == looped output.",
    "JL023": (
        "Confirm with `xtrax profile`: a large untraced wall time relative to device time with "
        "exec/element >= 0.5 indicates per-iteration syncs. Fix by accumulating on device "
        "(lax.scan / vmap) and calling device_get once after the loop."
    ),
    "JL022": "Confirm with `xtrax profile`: steady-state n_compilations > 0 per unit is the retrace signature. Fix by building the jitted function once outside the loop and passing loop-varying values as arguments.",
    "JL021": "Confirm with `xtrax profile <entrypoint> --scale-axis <replicate axis>`: exec/element >= 0.5 is the host-loop signature. Fix by batching the replicate axis (jax.vmap, or batched NumPy/einsum on host) and test batched == looped output.",
}

KNOWN_RULE_IDS: frozenset[str] = frozenset(rule_id for rule_id, _, _ in RULES)

# Rules that no longer exist. They never fire, but settings that name them stay valid.
# JL002 (0.6.0): said `@jax.jit` on a short helper blocks fusion. XLA inlines a nested jit; see
# scripts/experiments/jl002_nested_jit.py.
RETIRED_RULE_IDS: frozenset[str] = frozenset({"JL002"})


def describe_rules() -> str:
    lines = []
    for rid, sev, desc in RULES:
        lines.append(f"{rid}\t[{sev.value}]\t{desc}")
    return "\n".join(lines)
