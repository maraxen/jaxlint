"""Does ``jax.jit`` on a small helper change how XLA fuses a jitted caller? (JL002's claim)

Each case is compiled twice: with the plain helper and with ``jax.jit(helper)``. The control
puts an optimization barrier around the helper, which does block fusion, and must be detected.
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

LOG = logging.getLogger("jl002_nested_jit")
Helper = Callable[[jax.Array], jax.Array]


def helper(x: jax.Array) -> jax.Array:
    return jnp.sin(x) * 2.0 + 1.0


def barrier_helper(x: jax.Array) -> jax.Array:
    return jax.lax.optimization_barrier(helper(jax.lax.optimization_barrier(x)))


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
    # XLA:CPU wraps parallel fusions in calls of its own, so calls are compared, not required to be 0.
    return len(re.findall(r" fusion\(", text)), len(re.findall(r" call\(", text))


def runtime_ratio(plain: Callable, nested: Callable, x: jax.Array, repeats: int) -> float:
    """Median run time of ``nested`` over ``plain``, alternating which runs first."""
    fns = [jax.jit(plain), jax.jit(nested)]
    for f in fns:
        jax.block_until_ready(f(x))
    walls: tuple[list[float], list[float]] = ([], [])
    for i in range(repeats):
        for k in (0, 1) if i % 2 == 0 else (1, 0):
            t0 = time.perf_counter()
            jax.block_until_ready(fns[k](x))
            walls[k].append(time.perf_counter() - t0)
    return statistics.median(walls[1]) / statistics.median(walls[0])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--size", type=int, default=2_000_000)
    parser.add_argument("--repeats", type=int, default=41)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    x = jnp.linspace(0.1, 1.0, args.size)
    rows = {}
    for name, build in CASES.items():
        plain, nested = build(helper), build(jax.jit(helper))
        (pf, pc), (nf, nc) = structure(plain, x), structure(nested, x)
        ratio = runtime_ratio(plain, nested, x, args.repeats)
        rows[name] = {"fusions": [pf, nf], "calls": [pc, nc], "runtime_ratio": ratio}
        LOG.info("%-22s fusions %d/%d calls %d/%d ratio %.3f", name, pf, nf, pc, nc, ratio)

    control = [structure(CASES["two_calls"](h), x)[0] for h in (helper, barrier_helper)]
    LOG.info("control (barrier): fusions %d/%d", *control)
    by_ratio = sorted(rows, key=lambda n: rows[n]["runtime_ratio"], reverse=True)
    ratios = [rows[n]["runtime_ratio"] for n in by_ratio]
    result = {
        "backend": jax.default_backend(),
        "jax_version": jax.__version__,
        "n_cases": len(rows),
        "n_structure_changed": sum(
            r["fusions"][0] != r["fusions"][1] or r["calls"][0] != r["calls"][1]
            for r in rows.values()
        ),
        "control_detected": control[1] > control[0],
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
