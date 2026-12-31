# jaxlint-expect: none
"""A short @jax.jit helper is fine: XLA inlines it (JL002, retired in 0.6.0)."""

import jax


@jax.jit
def _short_helper(x):
    """Keep body tiny (<15 stmt nodes in heuristic)."""
    return x + 1
