"""Does ``jax.jit`` on a small helper change how XLA fuses a jitted caller? (JL002's claim)

Each case is compiled with the plain helper and with ``jax.jit(helper)``. Two controls:

* positive: the same nested jit marked ``inlineable="false"``, so XLA keeps it as a separate call.
  That is what JL002 says a nested jit does by default. It must be detected in every case.
* null: the plain version timed against a second compile of itself, which gives the noise.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import statistics
import time
from collections.abc import Callable
from pathlib import Path

import jax
import jax.numpy as jnp
from jax.experimental.xla_metadata import set_xla_metadata

LOG = logging.getLogger("jl002_nested_jit")
Helper = Callable[[jax.Array], jax.Array]


def helper(x: jax.Array) -> jax.Array:
    return jnp.sin(x) * 2.0 + 1.0


def kept_call(x: jax.Array) -> jax.Array:
    with set_xla_metadata(inlineable="false"):
        return jax.jit(helper)(x)


def chain(h: Helper, x: jax.Array, n: int) -> jax.Array:
    for _ in range(n):
        x = h(x) * 0.5
    return x


CASES: dict[str, Callable[[Helper], Callable[[jax.Array], object]]] = {
    "two_calls": lambda h: lambda x: jnp.exp(h(h(x)) - x),
    "chain_of_8": lambda h: lambda x: chain(h, x, 8),
    "into_reduction": lambda h: lambda x: jnp.sum(h(x) * h(x + 1.0)),
    "grad": lambda h: jax.grad(lambda x: h(h(x)).sum()),
    "value_and_grad_chain": lambda h: jax.value_and_grad(lambda x: chain(h, x, 6).sum()),
    "vmap": lambda h: lambda x: jax.vmap(h)(x.reshape(-1, 100)),
    "scan": lambda h: lambda x: jax.lax.scan(lambda c, _: (h(c) * 0.5, None), x, None, length=8)[0],
    "fori_loop": lambda h: lambda x: jax.lax.fori_loop(0, 8, lambda _, c: h(c) * 0.5, x),
    "cond": lambda h: lambda x: jax.lax.cond(x[0] > 0, lambda y: h(y) + 1.0, lambda y: h(y) - 1.0, x),
}


def structure(fn: Callable[[jax.Array], object], x: jax.Array) -> tuple[int, int]:
    """``(fusions, calls)`` in the optimized HLO of ``jit(fn)``."""
    text = jax.jit(fn).lower(x).compile().as_text()
    return len(re.findall(r" fusion\(", text)), len(re.findall(r" call\(", text))


def best_times(fns: list[Callable], x: jax.Array, repeats: int) -> list[float]:
    """Fastest run of each function, taking turns; the minimum is least affected by other load."""
    jitted = [jax.jit(lambda v, f=f: f(v)) for f in fns]
    for f in jitted:
        jax.block_until_ready(f(x))
    best = [float("inf")] * len(fns)
    for i in range(repeats):
        for k in range(len(fns)):
            k = (k + i) % len(fns)
            t0 = time.perf_counter()
            jax.block_until_ready(jitted[k](x))
            best[k] = min(best[k], time.perf_counter() - t0)
    return best


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--size", type=int, default=20_000)
    parser.add_argument("--repeats", type=int, default=3000)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    x = jnp.linspace(0.1, 1.0, args.size)
    rows = {}
    for name, build in CASES.items():
        plain, nested, kept = build(helper), build(jax.jit(helper)), build(kept_call)
        shapes = [structure(f, x) for f in (plain, nested, kept)]
        t_plain, t_nested, t_again = best_times([plain, nested, plain], x, args.repeats)
        rows[name] = {
            "fusions_calls": {"plain": shapes[0], "nested": shapes[1], "kept_call": shapes[2]},
            "runtime_ratio": t_nested / t_plain,
            "null_ratio": max(t_again / t_plain, t_plain / t_again),
        }
        LOG.info("%-22s %s", name, rows[name])

    by_ratio = sorted(rows, key=lambda n: rows[n]["runtime_ratio"], reverse=True)
    ratios = [rows[n]["runtime_ratio"] for n in by_ratio]
    result = {
        "backend": jax.default_backend(),
        "jax_version": jax.__version__,
        "n_cases": len(rows),
        "n_structure_changed": sum(
            r["fusions_calls"]["plain"] != r["fusions_calls"]["nested"] for r in rows.values()
        ),
        "n_control_detected": sum(
            r["fusions_calls"]["plain"] != r["fusions_calls"]["kept_call"] for r in rows.values()
        ),
        "noise_ratio": max(r["null_ratio"] for r in rows.values()),
        "max_runtime_ratio": ratios[0],
        "max_runtime_ratio__worst_unit": by_ratio[0],
        "max_runtime_ratio__second": ratios[1],
        "max_runtime_ratio__median": statistics.median(ratios),
        "max_runtime_ratio__n_units": len(ratios),
        "max_runtime_ratio__n_over": sum(r > 1.10 for r in ratios),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({**result, "cases": rows}, indent=2) + "\n", encoding="utf-8")
    if results_path := os.environ.get("BTH_RESULTS_PATH"):
        Path(results_path).write_text(json.dumps(result), encoding="utf-8")


if __name__ == "__main__":
    main()
