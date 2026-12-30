# jaxlint-expect: JD002
"""Key-axis and restart-shaped loops that must NOT be flagged by JL021."""

import jax


def make_layer(key, dim):
    """Stand-in layer constructor."""
    return jax.random.normal(key, (dim,))


def train(state, k, n, train_step):
    """Training loop over split keys whose state is carried across iterations."""
    keys = jax.random.split(k, n)
    losses = []
    for key in keys:  # noflag
        state, loss = train_step(state, key)
        losses.append(loss)
    return state, losses


def chain(x0, keys, mh_step):
    """Markov chain whose state is carried through the loop."""
    x = x0
    out = []
    for i in range(len(keys)):  # noflag
        x = mh_step(x, keys[i])
        out.append(x)
    return out


class Net:
    """Layers built in the constructor from split keys."""

    def __init__(self, k, dims):
        """Build one layer per key, by index and by zip."""
        keys = jax.random.split(k, len(dims))
        self.layers = []
        for index in range(len(dims)):  # noflag
            self.layers.append(make_layer(keys[index], dims[index]))
        for key, d in zip(keys, dims):  # noflag
            self.layers.append(make_layer(key, d))


def apply_all(keys, layers, x):
    """Layers paired with keys by enumerate index; the target is not a range."""
    out = []
    for i, layer in enumerate(layers):  # noflag
        out.append(layer(x, keys[i]))
    return out


def rebound_keys(k, n, d, draw):
    """Keys rebound to a non-split value before the loop."""
    keys = jax.random.split(k, n)
    keys = sorted(d)
    out = []
    for key in keys:  # noflag
        out.append(draw(key))
    return out


def iterate_keys_param(keys, draw):
    """A keys parameter iterated directly is not a split-derived axis."""
    out = []
    for key in keys:  # noflag
        out.append(draw(key))
    return out


def restart_like(n_initial, hidden_inits, fit):
    """Names that only look like restarts."""
    out = []
    for i in range(n_initial):  # noflag
        out.append(fit(i))
    for h in hidden_inits:  # noflag
        out.append(fit(h))
    return out


def counts_update(states, n_frames, counts):
    """Per-element scatter update over a frame index (deferred, not a key axis)."""
    for f in range(n_frames):  # noflag
        counts = counts.at[states[0, f], states[1, f]].add(1)
    return counts
