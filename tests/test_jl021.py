"""JL021: host loop over replicates/resamples should batch the replicate axis."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from jaxlint.core.config import LintConfig
from jaxlint.core.diagnostic import Diagnostic, Severity
from jaxlint.core.runner import run_checks
from jaxlint.core.rules import RULE_FOLLOWUPS, RULES
from jaxlint.core.sensors import perf_diagnostics_from_tree


def _jl021(src: str) -> list[Diagnostic]:
    tree = ast.parse(src)
    diags = perf_diagnostics_from_tree(Path("snippet.py"), LintConfig(), tree)
    return [d for d in diags if d.rule_id == "JL021"]


def _lines(src: str) -> list[int]:
    return [d.line for d in _jl021(src)]


# --- positives -------------------------------------------------------------------


def test_numpy_bootstrap_append_flags_outer_for_line() -> None:
    src = (
        "import numpy as np\n"
        "def f(data, n_boot):\n"
        "    out = []\n"
        "    for _ in range(n_boot):\n"
        "        s = np.random.choice(data, size=len(data))\n"
        "        out.append(np.mean(s))\n"
        "    return out\n"
    )
    diags = _jl021(src)
    assert [d.line for d in diags] == [4]
    assert diags[0].severity == Severity.INFO
    assert "Host loop over n_boot replicates" in diags[0].message
    assert "np.random.choice" in diags[0].message
    assert "xtrax profile" in diags[0].message


def test_subscript_assignment_over_name_iterable_flags() -> None:
    src = (
        "def f(boot_keys, fit):\n"
        "    res = {}\n"
        "    for key in boot_keys:\n"
        "        res[key] = fit(key)\n"
        "    return res\n"
    )
    assert _lines(src) == [3]


def test_enumerate_over_replicate_name_with_augassign_flags() -> None:
    src = (
        "def f(boot_samples, g):\n"
        "    total = 0.0\n"
        "    for i, s in enumerate(boot_samples):\n"
        "        total += g(s)\n"
        "    return total\n"
    )
    assert _lines(src) == [3]


def test_range_with_start_and_replicate_stop_flags() -> None:
    src = (
        "def f(x, n_replicates, fit):\n"
        "    arr = [None] * n_replicates\n"
        "    for i in range(0, n_replicates):\n"
        "        arr[i] = fit(x, i)\n"
        "    return arr\n"
    )
    assert _lines(src) == [3]


def test_scipy_per_replicate_fit_subscript_flags() -> None:
    src = (
        "import numpy as np\n"
        "from scipy.optimize import minimize\n"
        "def f(x0, n_boot):\n"
        "    fits = np.zeros((n_boot, 2))\n"
        "    for b in range(n_boot):\n"
        "        res = minimize(lambda p: p @ p, x0)\n"
        "        fits[b] = res.x\n"
        "    return fits\n"
    )
    diags = _jl021(src)
    assert [d.line for d in diags] == [5]
    assert "minimize" in diags[0].message


def test_permutation_and_seed_names_match() -> None:
    src = "def f(n_perm, stat, out):\n    for _ in range(n_perm):\n        out.append(stat())\n"
    assert _lines(src) == [2]


# --- negatives -------------------------------------------------------------------


def test_print_only_body_does_not_flag() -> None:
    src = "def f(n_boot):\n    for b in range(n_boot):\n        print(b)\n"
    assert _lines(src) == []


def test_unrelated_range_with_append_does_not_flag() -> None:
    src = (
        "def f(n, fn):\n"
        "    out = []\n"
        "    for i in range(n):\n"
        "        out.append(fn(i))\n"
        "    return out\n"
    )
    assert _lines(src) == []


def test_replicate_loop_without_accumulation_does_not_flag() -> None:
    src = "def f(x, n_boot, fit):\n    for _ in range(n_boot):\n        fit(x)\n"
    assert _lines(src) == []


def test_mc_replica_loop_is_not_a_resample_axis() -> None:
    src = (
        "def f(n_replicas, run_one):\n"
        "    out = []\n"
        "    for r in range(n_replicas):\n"
        "        out.append(run_one(r))\n"
        "    return out\n"
    )
    assert _lines(src) == []


def test_builtin_scalar_conversion_is_trivial() -> None:
    src = (
        "def f(n_boot, xs):\n"
        "    out = []\n"
        "    for b in range(n_boot):\n"
        "        out.append(float(xs[b]))\n"
        "    return out\n"
    )
    assert _lines(src) == []


def test_replicate_loop_with_only_trivial_calls_does_not_flag() -> None:
    src = (
        "def f(n_boot, xs):\n"
        "    out = []\n"
        "    for b in range(n_boot):\n"
        "        out.append(str(b))\n"
        "        out.append(len(xs))\n"
        "    return out\n"
    )
    assert _lines(src) == []


def test_timing_loop_with_only_time_calls_does_not_flag() -> None:
    src = (
        "import time\n"
        "def f(n_reps):\n"
        "    ts = []\n"
        "    for _ in range(n_reps):\n"
        "        t0 = time.perf_counter()\n"
        "        ts.append(time.perf_counter() - t0)\n"
        "    return ts\n"
    )
    assert _lines(src) == []


def test_loop_inside_jit_kernel_is_skipped() -> None:
    src = (
        "import jax\n"
        "@jax.jit\n"
        "def f(n_boot, x, fit):\n"
        "    acc = []\n"
        "    for _ in range(n_boot):\n"
        "        acc.append(fit(x))\n"
        "    return acc\n"
    )
    assert _lines(src) == []


def test_loop_inside_eqx_grad_kernel_is_skipped() -> None:
    src = (
        "import equinox as eqx\n"
        "@eqx.filter_grad\n"
        "def f(n_boot, x, fit):\n"
        "    acc = []\n"
        "    for _ in range(n_boot):\n"
        "        acc.append(fit(x))\n"
        "    return acc\n"
    )
    assert _lines(src) == []


def test_nested_same_name_loops_report_outer_only() -> None:
    src = (
        "def f(n_boot, xs, fit):\n"
        "    out = []\n"
        "    for _ in range(n_boot):\n"
        "        row = []\n"
        "        for _ in range(n_boot):\n"
        "            row.append(fit(xs))\n"
        "        out.append(row)\n"
        "    return out\n"
    )
    assert _lines(src) == [3]


def test_nested_different_name_loops_are_both_reported() -> None:
    src = (
        "def f(n_boot, n_perm, xs, fit):\n"
        "    out = []\n"
        "    for _ in range(n_boot):\n"
        "        row = []\n"
        "        for _ in range(n_perm):\n"
        "            row.append(fit(xs))\n"
        "        out.append(row)\n"
        "    return out\n"
    )
    assert _lines(src) == [3, 5]


# --- registration / fixtures -----------------------------------------------------


def test_rule_registered_as_info() -> None:
    entries = [r for r in RULES if r[0] == "JL021"]
    assert len(entries) == 1
    assert entries[0][1] == Severity.INFO


def test_rule_followup_points_at_xtrax_profile() -> None:
    text = RULE_FOLLOWUPS["JL021"]
    assert "xtrax profile" in text
    assert "0.5" in text
    assert "jax.vmap" in text


def test_bootstrap_fixture_flags_marked_loops(fixtures_dir: Path) -> None:
    p = fixtures_dir / "jl021_bootstrap_loop.py"
    diags = run_checks(
        [p], cfg=LintConfig(select=frozenset(["JL"])), perf=True, doc=False, mathjx=False
    )
    got = sorted(d.line for d in diags if d.rule_id == "JL021")
    expected = _marked_lines(p, "# flag")
    assert got == expected
    assert len(expected) == 2


def test_no_flag_fixture_is_clean(fixtures_dir: Path) -> None:
    p = fixtures_dir / "jl021_replicate_no_flag.py"
    diags = run_checks(
        [p], cfg=LintConfig(select=frozenset(["JL"])), perf=True, doc=False, mathjx=False
    )
    assert [d for d in diags if d.rule_id == "JL021"] == []


def test_clean_minimal_has_no_diagnostics(clean_fixture: Path) -> None:
    diags = run_checks([clean_fixture], cfg=LintConfig(), perf=True, doc=True, mathjx=True)
    assert diags == []


def _marked_lines(path: Path, marker: str) -> list[int]:
    return [
        i
        for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
        if line.rstrip().endswith(marker)
    ]


# --- recall: restarts and key-axis loops (spec 261230_jl021-recall) ---------------

_SPLIT_SPELLINGS = [
    ("import jax\n", "jax.random.split"),
    ("from jax import random\n", "random.split"),
    ("from jax.random import split\n", "split"),
]


def test_restart_range_with_block_until_ready_flags() -> None:
    src = (
        "import jax\n"
        "from mylib import fit_model\n"
        "def run(base_seed, n_inits, data):\n"
        "    results = []\n"
        "    for s in range(base_seed + 1, base_seed + n_inits):\n"
        "        model = fit_model(data, seed=s)\n"
        "        jax.block_until_ready(model)\n"
        "        results.append(model)\n"
        "    return results\n"
    )
    diags = _jl021(src)
    assert [d.line for d in diags] == [5]
    assert "Host loop over n_inits replicates calls fit_model" in diags[0].message


def test_loop_over_split_keys_flags() -> None:
    src = (
        "import jax\n"
        "def run(k, n, draw):\n"
        "    keys = jax.random.split(k, n)\n"
        "    out = []\n"
        "    for key in keys:\n"
        "        out.append(draw(key))\n"
        "    return out\n"
    )
    diags = _jl021(src)
    assert [d.line for d in diags] == [5]
    assert "Host loop over keys from keys calls draw" in diags[0].message


def test_enumerate_over_split_keys_flags() -> None:
    src = (
        "import jax\n"
        "def run(k, n, draw):\n"
        "    keys = jax.random.split(k, n)\n"
        "    out = []\n"
        "    for r, key in enumerate(keys):\n"
        "        out.append(draw(r, key))\n"
        "    return out\n"
    )
    assert _lines(src) == [5]


@pytest.mark.parametrize(("header", "call"), _SPLIT_SPELLINGS)
def test_inline_split_iterable_flags(header: str, call: str) -> None:
    src = (
        header
        + "def run(k, n, draw):\n"
        + "    out = []\n"
        + f"    for key in {call}(k, n):\n"
        + "        out.append(draw(key))\n"
        + "    return out\n"
    )
    diags = _jl021(src)
    assert [d.line for d in diags] == [4]
    assert "Host loop over keys from jax.random.split calls draw" in diags[0].message


@pytest.mark.parametrize(("header", "call"), _SPLIT_SPELLINGS)
def test_starred_split_target_flags(header: str, call: str) -> None:
    src = (
        header
        + "def run(k, n, draw):\n"
        + f"    key, *keys = {call}(k, n + 1)\n"
        + "    out = []\n"
        + "    for x in keys:\n"
        + "        out.append(draw(x))\n"
        + "    return out\n"
    )
    assert _lines(src) == [5]


def test_boot_keys_indexed_by_range_flags() -> None:
    src = (
        "import jax\n"
        "import numpy as np\n"
        "def boot(keys, B, draw):\n"
        "    out = []\n"
        "    for b in range(B):\n"
        "        out.append(np.asarray(draw(keys[b])))\n"
        "    return out\n"
    )
    diags = _jl021(src)
    assert [d.line for d in diags] == [5]
    assert "Host loop over keys from keys calls np.asarray" in diags[0].message


def test_nested_restart_loop_flags_outer_only() -> None:
    src = (
        "from mylib import init, step\n"
        "def run(n_restarts, m):\n"
        "    results = []\n"
        "    for r in range(n_restarts):\n"
        "        p = init()\n"
        "        for e in range(m):\n"
        "            p = step(p)\n"
        "        results.append(p)\n"
        "    return results\n"
    )
    assert _lines(src) == [4]


def test_nested_split_key_loops_report_outer_only() -> None:
    src = (
        "import jax\n"
        "def f(k, n, draw):\n"
        "    keys = jax.random.split(k, n)\n"
        "    out = []\n"
        "    for key in keys:\n"
        "        row = []\n"
        "        for key2 in keys:\n"
        "            row.append(draw(key, key2))\n"
        "        out.append(row)\n"
        "    return out\n"
    )
    assert _lines(src) == [5]


def test_name_rule_loop_nested_in_signal_loop_is_kept() -> None:
    src = (
        "import jax\n"
        "def f(boot_keys, B, draw):\n"
        "    out = []\n"
        "    for b in range(B):\n"
        "        row = []\n"
        "        for k in boot_keys:\n"
        "            row.append(draw(k))\n"
        "        out.append(draw(boot_keys[b]))\n"
        "    return out\n"
    )
    assert _lines(src) == [4, 6]


def test_training_loop_over_split_keys_with_carry_is_silent() -> None:
    src = (
        "import jax\n"
        "def train(state, k, n, train_step):\n"
        "    keys = jax.random.split(k, n)\n"
        "    losses = []\n"
        "    for key in keys:\n"
        "        state, loss = train_step(state, key)\n"
        "        losses.append(loss)\n"
        "    return state, losses\n"
    )
    assert _lines(src) == []


def test_chain_over_indexed_keys_with_carry_is_silent() -> None:
    src = (
        "import jax\n"
        "def chain(x0, keys, mh_step):\n"
        "    x = x0\n"
        "    out = []\n"
        "    for i in range(len(keys)):\n"
        "        x = mh_step(x, keys[i])\n"
        "        out.append(x)\n"
        "    return out\n"
    )
    assert _lines(src) == []


def test_apply_gradients_receiver_carry_is_silent() -> None:
    src = (
        "import jax\n"
        "def fit(state, k, n, grads_fn):\n"
        "    keys = jax.random.split(k, n)\n"
        "    hist = []\n"
        "    for key in keys:\n"
        "        state = state.apply_gradients(grads=grads_fn(state, key))\n"
        "        hist.append(state.step)\n"
        "    return state, hist\n"
    )
    assert _lines(src) == []


def test_epochs_over_keys_with_nested_carry_are_silent() -> None:
    src = (
        "import jax\n"
        "def epochs(state, k, n, step):\n"
        "    keys = jax.random.split(k, n)\n"
        "    hist = []\n"
        "    for key in keys:\n"
        "        for _ in range(4):\n"
        "            state = step(state, key)\n"
        "        hist.append(state)\n"
        "    return hist\n"
    )
    assert _lines(src) == []


@pytest.mark.parametrize("method", ["__init__", "__post_init__"])
def test_constructor_key_loops_are_silent(method: str) -> None:
    src = (
        "import jax\n"
        "class Net:\n"
        f"    def {method}(self, k, dims):\n"
        "        keys = jax.random.split(k, len(dims))\n"
        "        self.layers = []\n"
        "        for index in range(len(dims)):\n"
        "            self.layers.append(make_layer(keys[index], dims[index]))\n"
        "        for key, d in zip(keys, dims):\n"
        "            self.layers.append(make_layer(key, d))\n"
    )
    assert _lines(src) == []


def test_enumerate_layers_indexed_by_keys_is_silent() -> None:
    src = (
        "import jax\n"
        "def apply_all(keys, layers, x):\n"
        "    out = []\n"
        "    for i, layer in enumerate(layers):\n"
        "        out.append(layer(x, keys[i]))\n"
        "    return out\n"
    )
    assert _lines(src) == []


def test_split_then_rebound_keys_are_silent() -> None:
    src = (
        "import jax\n"
        "def f(k, n, d, draw):\n"
        "    keys = jax.random.split(k, n)\n"
        "    keys = sorted(d)\n"
        "    out = []\n"
        "    for key in keys:\n"
        "        out.append(draw(key))\n"
        "    return out\n"
    )
    assert _lines(src) == []


def test_keys_parameter_iterated_directly_is_silent() -> None:
    src = (
        "import jax\n"
        "def f(keys, draw):\n"
        "    out = []\n"
        "    for key in keys:\n"
        "        out.append(draw(key))\n"
        "    return out\n"
    )
    assert _lines(src) == []


def test_keys_parameter_indexed_without_jax_import_is_silent() -> None:
    src = (
        "import numpy as np\n"
        "def boot(keys, B, draw):\n"
        "    out = []\n"
        "    for b in range(B):\n"
        "        out.append(np.asarray(draw(keys[b])))\n"
        "    return out\n"
    )
    assert _lines(src) == []


def test_restart_like_names_that_do_not_match_are_silent() -> None:
    src = (
        "def f(n_initial, fit):\n"
        "    out = []\n"
        "    for i in range(n_initial):\n"
        "        out.append(fit(i))\n"
        "    return out\n"
        "def g(hidden_inits, fit):\n"
        "    out = []\n"
        "    for h in hidden_inits:\n"
        "        out.append(fit(h))\n"
        "    return out\n"
    )
    assert _lines(src) == []


def test_split_keys_loop_in_jit_kernel_is_silent() -> None:
    src = (
        "import jax\n"
        "@jax.jit\n"
        "def f(k, n, x, fit):\n"
        "    keys = jax.random.split(k, n)\n"
        "    acc = []\n"
        "    for key in keys:\n"
        "        acc.append(fit(x, key))\n"
        "    return acc\n"
    )
    assert _lines(src) == []


def test_indexed_counts_update_is_silent() -> None:
    src = (
        "def count(states, n_frames, counts):\n"
        "    for f in range(n_frames):\n"
        "        counts = counts.at[states[0, f], states[1, f]].add(1)\n"
        "    return counts\n"
    )
    assert _lines(src) == []


def test_key_axis_fixture_flags_marked_loops(fixtures_dir: Path) -> None:
    p = fixtures_dir / "jl021_key_axis_loops.py"
    diags = run_checks(
        [p], cfg=LintConfig(select=frozenset(["JL"])), perf=True, doc=False, mathjx=False
    )
    got = sorted(d.line for d in diags if d.rule_id == "JL021")
    expected = _marked_lines(p, "# flag")
    assert got == expected
    assert len(expected) == 5


def test_key_axis_no_flag_fixture_is_clean(fixtures_dir: Path) -> None:
    p = fixtures_dir / "jl021_key_axis_no_flag.py"
    diags = run_checks(
        [p], cfg=LintConfig(select=frozenset(["JL"])), perf=True, doc=False, mathjx=False
    )
    assert [d for d in diags if d.rule_id == "JL021"] == []


_CARRY_HEAD = (
    "import jax\nimport numpy as np\ndef f(k, n, step, state, fit, m, data):\n    out = []\n"
)


@pytest.mark.parametrize(
    "body",
    [
        # two-line carry: the usual training step
        "        new_state, loss = step(state, key)\n        state = new_state\n"
        "        out.append(loss)\n",
        # carry through arithmetic, not through a call
        "        state = 0.9 * state + jax.random.normal(key)\n        out.append(state)\n",
        # conditional first write does not hide the carry
        "        if state is None:\n            state = fit(key)\n"
        "        state = step(state, key)\n        out.append(state)\n",
        # attribute state
        "        m.params = step(m.params, key)\n        out.append(m.loss)\n",
        # running sum that is read back
        "        state += fit(key)\n        out.append(state)\n",
        # early stopping against the previous value
        "        loss = fit(key)\n        out.append(loss)\n"
        "        if abs(loss - state) < 1e-3:\n            break\n        state = loss\n",
    ],
)
def test_carried_state_shapes_are_silent(body: str) -> None:
    src = _CARRY_HEAD + "    for key in jax.random.split(k, n):\n" + body + "    return out\n"
    assert _lines(src) == []


@pytest.mark.parametrize(
    "body",
    [
        # rebinding a value made in this iteration is not a carry
        "        x = fit(key)\n        x = np.asarray(x)\n        out.append(x)\n",
        # values made and used inside a nested loop
        "        for d in data:\n            q = fit(d, key)\n            out.append(step(q))\n",
        # a sum that is only read after the loop
        "        state += fit(key)\n        out.append(fit(key))\n",
        # keeping the best of independent runs
        "        loss = fit(key)\n        out.append(loss)\n"
        "        if loss < state:\n            state = loss\n",
        # both branches set the value first
        "        if m:\n            x = fit(key)\n        else:\n            x = step(key)\n"
        "        out.append(x)\n",
    ],
)
def test_independent_iterations_still_flag(body: str) -> None:
    src = _CARRY_HEAD + "    for key in jax.random.split(k, n):\n" + body + "    return out\n"
    assert _lines(src) == [5]


def test_zip_over_split_keys_flags() -> None:
    src = (
        "import jax\n"
        "def f(k, n, xs, fit):\n"
        "    keys = jax.random.split(k, n)\n"
        "    out = []\n"
        "    for x, key in zip(xs, keys):\n"
        "        out.append(fit(x, key))\n"
        "    return out\n"
    )
    assert _lines(src) == [5]


@pytest.mark.parametrize("inner", ["for b in data:", "while step(b):"])
def test_restart_with_inner_training_loop_flags(inner: str) -> None:
    src = (
        "import jax\n"
        "def f(n_restarts, init, step, b, data):\n"
        "    losses = []\n"
        "    for r in range(n_restarts):\n"
        "        state = init(r)\n"
        f"        {inner}\n"
        "            state, loss = step(state, b)\n"
        "        losses.append(loss)\n"
        "    return losses\n"
    )
    assert _lines(src) == [4]


@pytest.mark.parametrize(
    "body",
    [
        "        x[i + 1] = kernel(keys[i], x[i])\n",
        "        prev = x[i - 1]\n        x[i] = kernel(keys[i], prev)\n",
        "        g = jax.grad(lambda p: kernel(p, keys[i]))(p)\n        p = p - g\n        x[i] = g\n",
    ],
)
def test_serial_chain_through_array_or_params_is_silent(body: str) -> None:
    src = (
        "import jax\n"
        "def f(keys, n, x, p, kernel):\n"
        "    for i in range(n):\n" + body + "    return x\n"
    )
    assert _lines(src) == []


@pytest.mark.parametrize(
    "body",
    [
        "        x[i] = kernel(keys[i])\n        y.append(x[i])\n",
        "        if p:\n            v = kernel(keys[i])\n        else:\n"
        "            raise ValueError\n        y.append(v)\n",
        "        if p:\n            continue\n        else:\n"
        "            v = kernel(keys[i])\n        y.append(v)\n",
        "        m = kernel(keys[i])\n        m.w = kernel(m.w)\n        y.append(m)\n",
    ],
)
def test_independent_key_loops_flag(body: str) -> None:
    src = (
        "import jax\n"
        "def f(keys, n, x, y, p, kernel):\n"
        "    for i in range(n):\n" + body + "    return x\n"
    )
    assert _lines(src) == [3]
