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
        "@jax.jit\ndef g(y):\n    return y / (d + EPS)\nreturn g(x)",
        "return x / max(n - 1, 1)",
        "return x / jax.lax.clip(1e-6, d, 10.0)",
        "return x / jnp.maximum(d, 1.0).astype(jnp.float32)",
        "s = jnp.maximum(d, 1.0)\ns *= 2.0\nreturn x / s",
        "return x / (d + 2 * 1e-8)",
        "eps = 1e-6 if flag else 1e-12\nreturn x / (d + eps)",
        "eps = jnp.finfo(d.dtype).eps * 10\nreturn x / (d + eps)",
        "class C:\n    s = 1.0\n    y = x / s\nreturn x",
        "return x / jax.lax.max(d, 1e-6)",
        "return x / d.clip(1e-6, 1.0)",
        "return x / d.clip(min=1e-6)",
        "if flag:\n    s = 1.0\nelse:\n    s = 2.0\nreturn x / s",
        "try:\n    s = d + eps\nfinally:\n    pass\nreturn x / s",
        "with ctx():\n    s = d + eps\nreturn x / s",
        "s = d + eps\nreturn jax.vmap(lambda y: y / s)(x)",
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
        "return x / d.clip(0, 1)",
        "return x / d.clip(-1.0, 1.0)",
        "return x / jnp.max(d, 1)",
        "return x / jnp.where(ok, 1.0, jnp.zeros_like(d))",
        "return x / jnp.where(ok, 1.0, SCALE)",
        "eps = 0.0\nreturn x / (d + eps)",
        "eps = jax.random.normal(key, d.shape)\nreturn x / eps",
        "eps = 1e-8\nif flag:\n    eps = 0.0\nreturn x / (d + eps)",
        "eps = 0.0 if flag else 1e-8\nreturn x / (d + eps)",
        "return x / jax.lax.clip(0.0, d, 1.0)",
        "return x / jax.lax.clip(0.0, 1.0, d)",
        "return x / jnp.where(ok, 1.0, jnp.array(0.0))",
        "return x / jnp.where(ok, 1.0, jnp.full(3, 0.0))",
        "z = 0.0\nif flag:\n    z = d\nreturn x / jnp.where(ok, 1.0, z)",
        "s = 1.0\ndef reset():\n    nonlocal s\n    s = d\nreset()\nreturn x / s",
        "def reset():\n    global LIMIT\n    LIMIT = d\nreset()\nreturn x / LIMIT",
        "s = d\nclass C:\n    s = 1.0\n    y = jax.vmap(lambda v: v / s)(x)\nreturn x",
        "s = 1.0\ns *= d\nreturn x / s",
        "return jax.vmap(lambda y: (s := y) + y / s)(x)",
        "s = 1.0\ny = (s := d) + x / s\nreturn y",
        "s = 1.0\nreturn [x / s for s in d]",
        "s = 1.0\nfor s in d:\n    x = x / s\nreturn x",
        "s = 1.0\nmatch d:\n    case [s]:\n        return x / s",
        "if ok is None:\n    ok = 1.0\n@jax.jit\ndef g(y):\n    return y / ok\nreturn g(x)",
        "s = 1.0\n@jax.jit\ndef g(y):\n    return y / s\ns = d\nreturn g(x)",
        "@jax.jit\ndef g(y, w=1.0 / N):\n    N = 2\n    return y\nreturn g(x)",
    ],
)
def test_jl012_unguarded_divisor(body: str) -> None:
    assert len(_lines("JL012", _kernel(body))) == 1


@pytest.mark.unit
def test_jl012_name_that_refers_to_itself_terminates() -> None:
    assert _lines("JL012", _kernel("while ok:\n    d = d\n    x = x / d\nreturn x")) != []


@pytest.mark.unit
def test_jl012_division_in_a_default_argument() -> None:
    source = "import jax\n\n\n@jax.jit\ndef f(x, y=1.0 / N):\n    N = 2\n    return x\n"
    assert _lines("JL012", source) == [5]


@pytest.mark.unit
@pytest.mark.parametrize(
    "body",
    [
        "a = 1.0\n" + "if ok:\n    a = a * 2.0\n" * 60 + "return x / a",
        "a0 = d\n" + "".join(f"a{i + 1} = a{i}\n" for i in range(600)) + "return x / a600",
        "\n".join(["x = x / d"] * 1000) + "\nreturn x",
        "for _ in d:\n" + "    s = jnp.maximum(d, 1.0)\n    x = x / s\n" * 1000 + "return x",
        "return x / (" + " * ".join(["2.0"] * 300) + ")",
        "return x / " + "9" * 400,
    ],
)
@pytest.mark.timeout(20)
def test_jl012_long_functions_stay_fast(body: str) -> None:
    _lines("JL012", _kernel(body))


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
        ("for b in range(n_boot):\n    out = np.append(out, stat(x, b))", True),
        ("for b in range(n_boot):\n    r = stat(x, b)\n    out[b] = r\n    s0 = max(s0, r)", True),
        ("for b in range(n_boot):\n    out[b] = stat(x, b)\n    s0 += 1\n    print(s0)", True),
        ("for b in range(n_boot):\n    s0 = s0.at[b].set(stat(x))\n    out.append(b)", True),
        ("for b in range(n_boot):\n    s0 = s0.at[b].set(stat(s0))\n    out.append(b)", False),
        ("for i in range(n_samples_per_edge):\n    out.append(shift(box, i))", True),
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
