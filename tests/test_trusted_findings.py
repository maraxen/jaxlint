"""JL012, JL021 and JL023: findings that were wrong stay gone, nearby real ones stay."""

from __future__ import annotations

import textwrap
from pathlib import Path

import pytest

from jaxlint.core.config import LintConfig
from jaxlint.core.runner import diagnostics_for_python_source


def _lines(rule: str, source: str) -> list[int]:
    cfg = LintConfig(select=frozenset({rule}))
    diags = diagnostics_for_python_source(Path("src/m.py"), textwrap.dedent(source), cfg=cfg)
    return [d.line for d in diags]


def _kernel(body: str, params: str = "x, d, ok") -> str:
    head = "import jax\nimport jax.numpy as jnp\n\nEPS: float = 1e-8\nSCALE = 0.0\nLIMIT = 1e-6\n\n\n"
    return f"{head}@jax.jit\ndef f({params}):\n" + textwrap.indent(textwrap.dedent(body), "    ")


@pytest.mark.unit
@pytest.mark.parametrize(
    "body",
    [
        "return x / 2",
        "return x / -2.0",
        "return x / (2.0 * jnp.pi)",
        "return x / (d + 1e-8)",
        "return x / (d + eps)",
        "return x / (d + EPS)",
        "return x / (d + LIMIT)",
        "return x / (d + cfg.eps)",
        "return x / (d + jnp.finfo(d.dtype).tiny)",
        "return x / jnp.sqrt(d + eps)",
        "return x / jnp.maximum(d, eps)",
        "return x / jnp.maximum(1.0, d)",
        "return x / jnp.clip(d, 1e-6)",
        "return x / jnp.clip(d, min=1e-6)",
        "return x / jnp.where(ok, d, 1.0)",
        "return x / jnp.where(ok, 1.0, d)",
        "safe = jnp.where(ok, d, 1.0)\nreturn x / safe",
        "safe = d\nsafe += 1e-8\nreturn x / safe",
        "if flag:\n    safe = d + 1e-8\nelse:\n    safe = 1.0\n    return x\nreturn x / (safe + eps)",
        "for _ in range(2):\n    safe = d + eps\n    x = x / safe\nreturn x",
        "def g(y):\n    return y / (d + EPS)\nreturn g(x)",
    ],
)
def test_jl012_guarded_divisor(body: str) -> None:
    assert _lines("JL012", _kernel(body)) == []


@pytest.mark.unit
@pytest.mark.parametrize(
    "body",
    [
        "return x / d",
        "return x / 0",
        "return x / (d + 0.0)",
        "return x / (d - 1e-8)",
        "return x / (d + SCALE)",
        "return x / (d + ok)",
        "return x / (2.0 * d)",
        "return x / d**2",
        "return x / jnp.sqrt(d)",
        "return x / jnp.maximum(d, 0.0)",
        "return x / jnp.minimum(d, 1.0)",
        "return x / jnp.clip(d, 0.0, 1.0)",
        "return x / jnp.clip(d, None, 1.0)",
        "return x / jnp.where(ok, d, 0.0)",
        "return x / jnp.where(ok, 1.0, 0.0)",
        "return x / jnp.where(ok, d, x)",
        "safe = d + 1e-8\nsafe = d\nreturn x / safe",
        "safe = d + 1e-8\nif flag:\n    safe = d\nreturn x / safe",
        "safe = d + 1e-8\nsafe *= d\nreturn x / safe",
        "safe = d + 1e-8\nsafe, x = d, x\nreturn x / safe",
        "safe = 1.0\nfor _ in range(2):\n    x = x / safe\n    safe = d\nreturn x",
        "safe = safe_of(d)\nreturn x / safe",
        "EPSILON_LIKE = d\nreturn x / EPSILON_LIKE",
        "LIMIT = d\nreturn x / (x + LIMIT)",
    ],
)
def test_jl012_unguarded_divisor(body: str) -> None:
    assert len(_lines("JL012", _kernel(body))) == 1


@pytest.mark.unit
def test_jl012_name_that_refers_to_itself_terminates() -> None:
    assert _lines("JL012", _kernel("while ok:\n    d = d\n    x = x / d\nreturn x")) != []


_LOOP_HEAD = "import time\nimport jax\nimport numpy as np\n\n\n"


@pytest.mark.unit
@pytest.mark.parametrize(
    ("body", "flagged"),
    [
        # A chain: each sweep starts from the last one.
        ("s = s0\nfor _ in range(n_samples):\n    s = sweep(s)\n    out.append(s)", False),
        ("for i in range(n_samples):\n    s = sweep(s0, i)\n    out.append(s)", True),
        # A benchmark; time.time() for a progress line is not one.
        ("for _ in range(n_samples):\n    t = time.perf_counter()\n    run()\n    out.append(t)", False),
        ("for i in range(n_samples):\n    t = time.time()\n    out.append(run(i))\n    log(t)", True),
        # Tiles in space.
        ("for i in range(n_reps_per_dim[0]):\n    out.append(shift(box, i))", False),
        ("for i in range(n_reps):\n    out.append(shift(box, i))", True),
        ("for b in range(n_boot):\n    out[b] = stat(rng.permutation(x))", True),
        ("for b in range(n_boot):\n    total += stat(x, b)", True),
    ],
)
def test_jl021_name_rule(body: str, flagged: bool) -> None:
    source = _LOOP_HEAD + "def f(x, s0, box, rng, n_samples, n_reps, n_boot, out, total):\n"
    assert bool(_lines("JL021", source + textwrap.indent(body, "    "))) is flagged


@pytest.mark.unit
@pytest.mark.parametrize(
    ("body", "flagged"),
    [
        ("shape = jnp.shape(x)\nfor i in xs:\n    out.append(int(shape[0]))", False),
        ("total = jnp.sum(x)\nfor i in xs:\n    out.append(int(total))", True),
        ("self.a, self.b = jnp.split(x, 2)\nfor i in xs:\n    out.append(int(self.order))", False),
        ("d[i], e = jnp.split(x, 2)\nfor i in xs:\n    out.append(int(i))", False),
        ("a, *b = jnp.split(x, 2)\nfor i in xs:\n    out.append(float(b[0]))", True),
        ("(a, c), b = jax.lax.scan(g, x, xs)\nfor i in xs:\n    out.append(float(c))", True),
        ("for i in xs:\n    out.append(float(chi2.cdf(i, 3)))", True),
    ],
)
def test_jl023_device_values(body: str, flagged: bool) -> None:
    head = "import jax\nimport jax.numpy as jnp\nfrom jax.scipy.stats import chi2\n\n\n"
    source = head + "def f(self, x, xs, out, d, g, i):\n" + textwrap.indent(body, "    ")
    assert bool(_lines("JL023", source)) is flagged
