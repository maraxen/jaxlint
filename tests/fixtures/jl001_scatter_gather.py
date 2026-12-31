# jaxlint-expect: JD002, JL001
import jax


@jax.jit
def bad(h, idx, neighbor_idx):
    """Violates JL001."""
    x = h.at[idx].set(1.0)
    return x[neighbor_idx]
