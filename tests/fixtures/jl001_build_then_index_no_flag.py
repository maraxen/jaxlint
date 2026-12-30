# jaxlint-expect: none
"""JL001 false-positive regression (issue #26): build-then-index is not flagged.

A scatter into a freshly built array (``jnp.empty``, ``jnp.zeros_like``), into a
subscripted array (``remove[order]``), or a chained ``.at[].set()`` has no
existing array to read back, so it is not the scatter+gather anti-pattern.
A scatter into an existing array is only flagged when its result is read in the
immediately next statement; reads further away, or reads only inside a nested
def that directly follows, do not count.
"""

import jax.numpy as jnp


def inverse_permutation_late_read(order, n):
    """Inverse permutation, read two statements after the scatter.

    Parameters
    ----------
    order : array
        Permutation indices.
    n : int
        Length of the permutation.

    Returns
    -------
    array
        The scaled inverse permutation.
    """
    inv = jnp.empty(n).at[order].set(jnp.arange(n))
    scale = 2
    return inv[order] * scale


def inverse_permutation_next_read(order, n):
    """Inverse permutation, read in the next statement.

    Parameters
    ----------
    order : array
        Permutation indices.
    n : int
        Length of the permutation.

    Returns
    -------
    array
        The inverse permutation gathered at ``order``.
    """
    inv = jnp.empty(n).at[order].set(jnp.arange(n))
    return inv[order]


def zeros_like_scatter(size, g, s):
    """Scatter into a zeros_like buffer, read immediately.

    Parameters
    ----------
    size : array
        Array whose shape seeds the buffer.
    g : array
        Scatter indices.
    s : array
        Scatter values.

    Returns
    -------
    array
        The gathered buffer.
    """
    out = jnp.zeros_like(size).at[g].set(s)
    return out[g]


def subscripted_base_scatter(remove, order, idx):
    """Scatter into a subscripted array, then read the result.

    Parameters
    ----------
    remove : array
        Boolean mask.
    order : array
        Ordering used to subscript ``remove``.
    idx : array
        Gather index.

    Returns
    -------
    bool
        The gathered mask value.
    """
    sorted_remove = remove[order].at[0].set(False)
    return sorted_remove[idx]


def chained_scatter(x, a, b):
    """Chained scatter: the outer ``.at[]`` base is a call, not an array.

    Parameters
    ----------
    x : array
        Source array.
    a : int
        First scatter index.
    b : int
        Second scatter index.

    Returns
    -------
    array
        The first element of the chained result.
    """
    y = x.at[a].set(x).at[b].set(x)
    return y[0]


def read_only_in_nested_def(h, i, v):
    """Existing-array scatter read only inside a nested def that follows it.

    Parameters
    ----------
    h : array
        Existing array.
    i : int
        Scatter index.
    v : float
        Scatter value.

    Returns
    -------
    callable
        A closure that reads the scattered array.
    """
    y = h.at[i].set(v)

    def getter(k):
        """Read the scattered array.

        Parameters
        ----------
        k : int
            Gather index.

        Returns
        -------
        float
            The gathered element.
        """
        return y[k]

    return getter
