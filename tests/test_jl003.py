"""JL003: loops in a JAX kernel, except short loops whose length is fixed in the source."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from jaxlint.core.sensors.loops import loop_diagnostics


def _lines(header: str) -> list[int]:
    src = f"import jax\n@jax.jit\ndef f(x, n, xs):\n    {header}\n        x = x + 1\n    return x\n"
    return [d.line for d in loop_diagnostics(ast.parse(src), Path("m.py"))]


@pytest.mark.unit
@pytest.mark.parametrize(
    "header",
    [
        "for i in range(3):",
        "for i in range(16):",
        "for i in range(3, -1, -1):",
        "for a in (1, 2):",
        "for a in [x, n]:",
        "for i, a in enumerate((x, n)):",
        "for i, a in enumerate((x, n), start=1):",
        "for i, a in zip(range(3), xs):",
        "for i, a in zip(range(3), range(100)):",
        "for i in range(-2, 2):",
    ],
)
def test_short_fixed_loop_is_silent(header: str) -> None:
    assert _lines(header) == []


@pytest.mark.unit
@pytest.mark.parametrize(
    "header",
    [
        "for i in range(17):",
        "for i in range(-20, 2):",
        "for i in range(10**20):",
        "for i in range(100000000000000000000):",
        "for i in range(n):",
        "for i in range(0, 4, n):",
        "for i in range(0, 4, 0):",
        "for i in range(True):",
        "for a in xs:",
        "for a in (1, *xs):",
        "for i, a in enumerate(xs):",
        "for a in zip(xs, xs):",
        "for a in zip():",
        "while n:",
    ],
)
def test_other_loops_still_flag(header: str) -> None:
    assert _lines(header) == [4]


@pytest.mark.unit
def test_long_loop_inside_short_loop_still_flags() -> None:
    src = (
        "import jax\n@jax.jit\ndef f(x, n):\n    for i in range(2):\n"
        "        for j in range(n):\n            x = x + j\n    return x\n"
    )
    assert [d.line for d in loop_diagnostics(ast.parse(src), Path("m.py"))] == [5]
