# jaxlint-expect: JD002, JL021
"""Host loops over restarts and PRNG-key arrays that should be batched."""

import jax
import numpy as np
from mylib import fit_model, init, step


def restarts(base_seed, n_inits, data):
    """Restart loop whose iterable is an offset seed range."""
    results = []
    for s in range(base_seed + 1, base_seed + n_inits):  # flag
        model = fit_model(data, seed=s)
        jax.block_until_ready(model)
        results.append(model)
    return results


def draw_each(k, n, draw):
    """Loop over an enumerated key array made by jax.random.split."""
    keys = jax.random.split(k, n)
    out = []
    for r, key in enumerate(keys):  # flag
        out.append(draw(r, key))
    return out


def draw_inline(k, n, draw):
    """Loop over an inline jax.random.split call."""
    out = []
    for key in jax.random.split(k, n):  # flag
        out.append(draw(key))
    return out


def boot(keys, B, draw):
    """Bootstrap over a key parameter indexed by the loop."""
    out = []
    for b in range(B):  # flag
        out.append(np.asarray(draw(keys[b])))
    return out


def nested_restarts(n_restarts, m):
    """Restart loop whose inner loop carries the state."""
    results = []
    for r in range(n_restarts):  # flag
        p = init()
        for e in range(m):
            p = step(p)
        results.append(p)
    return results
