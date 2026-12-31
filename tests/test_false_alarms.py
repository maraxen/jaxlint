"""Cases that jaxlint used to flag wrongly, and the close neighbours it must still flag."""

from pathlib import Path

import pytest

from jaxlint.core.config import LintConfig
from jaxlint.core.runner import diagnostics_for_python_source

HEAD = "import jax\nimport jax.numpy as jnp\n\n\n"


def rules(source: str, rule: str, path: Path = Path("m.py")) -> int:
    cfg = LintConfig(select=frozenset({rule}))
    return len(diagnostics_for_python_source(path, HEAD + source, cfg=cfg))


@pytest.mark.parametrize(
    ("comment", "count"),
    [
        ("# noqa: JL012", 0),
        ("# NOQA:E501, JL012  reason", 0),
        ("# type: ignore  # noqa: JL012", 0),
        ("# noqa: JL012  # jaxlint: ignore[JL003]", 0),
        ("# noqa", 1),
        ("# noqa: E501", 1),
        ("# about noqa JL012", 1),
    ],
)
def test_noqa(comment: str, count: int) -> None:
    assert rules(f"@jax.jit\ndef f(x, d):\n    return x / d  {comment}\n", "JL012") == count


@pytest.mark.parametrize(
    ("index", "count"),
    [("[None]", 0), ("[None, :]", 0), ("[..., None]", 0), ("[0]", 1), ("[None, 1:]", 1)],
)
def test_adding_an_axis_is_not_a_read(index: str, count: int) -> None:
    assert rules(f"def f(t, p):\n    return t.at[p].set(1){index}\n", "JL001") == count
    assert rules(f"def f(t, p):\n    y = t.at[p].set(1)\n    return y{index}\n", "JL001") == count


@pytest.mark.parametrize(
    ("iterable", "count"),
    [
        ("range(x.ndim)", 0),
        ("range(len(x.shape) - 1)", 0),
        ("range(1, x.ndim)", 0),
        ("range(x.shape[0])", 1),
        ("range(len(x))", 1),
        ("range(x.ndim * 1000)", 1),
        ("range(n)", 1),
    ],
)
def test_loop_over_axes(iterable: str, count: int) -> None:
    source = f"@jax.jit\ndef f(x, n):\n    for _ in {iterable}:\n        x = x[..., None]\n    return x\n"
    assert rules(source, "JL003") == count


@pytest.mark.parametrize(
    ("body", "count"),
    [
        ("return x / x.shape[0]", 0),
        ("return x / x.size", 0),
        ("return x / len(x)", 0),
        ("n = x.shape[0]\n    return x / n", 0),
        ("n, q = x.shape\n    return x / q", 0),
        ("*_, n, q = x.shape[:]\n    return x / float(n)", 0),
        ("return jnp.ones(k) / k", 0),
        ("return jnp.full((3,), 1.0) / k", 1),
        ("return x / (x.shape[0] - 1)", 1),
        ("return x / x.shape", 1),
        ("n = x.shape[0]\n    if k:\n        n = k\n    return x / n", 1),
        ("n, q = k\n    return x / q", 1),
        ("return jnp.ones(x.shape[0]) * 2 / k", 1),
        ("return jnp.zeros(k) / k", 1),
    ],
)
def test_division_by_a_size(body: str, count: int) -> None:
    assert rules(f"@jax.jit\ndef f(x, k):\n    {body}\n", "JL012") == count


@pytest.mark.parametrize(
    "read", ["[None][0]", "[None, :][0, 1]", "[..., None][1]", "[:][1]", "[()][0]"]
)
def test_a_read_after_a_new_axis_still_counts(read: str) -> None:
    assert rules(f"def f(t, p):\n    return t.at[p].set(1){read}\n", "JL001") == 1
    assert rules(f"def f(t, p):\n    y = t.at[p].set(1)\n    return y{read}\n", "JL001") == 1


@pytest.mark.parametrize(
    "iterable",
    [
        "range(x.ndim, 10000)",
        "range(x.ndim + 10000)",
        "range(len(x.shape), 10000)",
        "range(-10000, x.ndim)",
    ],
)
def test_a_long_loop_that_mentions_the_rank(iterable: str) -> None:
    source = f"@jax.jit\ndef f(x):\n    for _ in {iterable}:\n        x = x + 1\n    return x\n"
    assert rules(source, "JL003") == 1


@pytest.mark.parametrize(
    "body",
    [
        "n = x.shape[0]\n    n -= x.shape[0]\n    return x / n",
        "n = k\n    n += x.size\n    return x / n",
        "return x / jnp.where(k > 0, x.shape[0], k)",
        "return x / len([v for v in k if v])",
    ],
)
def test_a_size_that_no_longer_guards(body: str) -> None:
    assert rules(f"@jax.jit\ndef f(x, k):\n    {body}\n", "JL012") == 1


def test_where_with_a_size_and_a_constant_is_guarded() -> None:
    assert (
        rules("@jax.jit\ndef f(x, k):\n    return x / jnp.where(k, x.shape[0], 1)\n", "JL012") == 0
    )
