"""JL023: transfers that cannot move out of their loop."""

from pathlib import Path

import pytest

from jaxlint.core.runner import diagnostics_for_python_source

HEAD = "import random\n\nimport jax\nimport jax.numpy as jnp\nimport numpy as np\n\n\n"


def count(body: str, header: str = "for i in range(n):") -> int:
    lines = "\n".join("        " + line for line in body.split("\n"))
    source = (
        f"{HEAD}def f(x, n, key, out, names, acc):\n    y = jnp.sum(x)\n    e = jnp.cumsum(x)\n    {header}\n{lines}\n"
    )
    found = diagnostics_for_python_source(Path("src/pkg/m.py"), source)
    return sum(d.rule_id == "JL023" for d in found)


@pytest.mark.parametrize(
    "body",
    [
        "if float(y) < 0:\n    break",
        "if float(y) < acc:\n    acc = y\nprint(acc)",
        "done = bool(y)\nif done:\n    break",
        "loss = y.item()\nif loss < acc:\n    acc = loss",
        "if bool(jnp.all(x[0])):\n    return i",
        "k = int(y)\nacc.append(names[k])",
        "acc.append(names[int(y)])",
        "for j in range(int(y)):\n    pass",
        "random.Random(int(y)).shuffle(names)",
        "out[i:i + 8] = np.asarray(y)",
        "out[i:i + 8], acc[i:i + 8] = np.asarray(y), np.asarray(y)",
        "out[i:i + 8] = np.asarray(y)[:8]",
    ],
)
def test_needed_on_host(body: str) -> None:
    assert count(body) == 0


def test_chunk_appended_in_a_stepped_loop() -> None:
    assert count("acc.append(np.asarray(y))", "for i in range(0, n, 8):") == 0


@pytest.mark.parametrize(
    "body",
    [
        "acc.append(float(y))",
        "acc.append(np.asarray(y))",
        "out[i] = np.asarray(y)",
        "loss = float(y)\nif i % 10 == 0:\n    print(loss)",
        "k = float(y)\nacc.append(names[i])",
        "k = int(y)\nacc.append(k)",
        "lo = float(y)\nmask = x >= lo\nif i:\n    pass",
        "if float(y) > 1:\n    names.append(i)",
    ],
)
def test_still_reported(body: str) -> None:
    assert count(body) == 1


def test_element_of_an_array_made_before_the_loop_is_reported() -> None:
    source = (
        f"{HEAD}def f(key, names, acc):\n    perm = jax.random.permutation(key, 8)\n"
        "    for i in range(8):\n        acc.append(names[int(perm[i])])\n"
    )
    found = diagnostics_for_python_source(Path("src/pkg/m.py"), source)
    assert sum(d.rule_id == "JL023" for d in found) == 1


@pytest.mark.parametrize(
    "body",
    [
        "out[i, :] = np.asarray(y)",
        "out[:, i] = np.asarray(y)",
        "out[i : i + 1] = float(y)",
        "assert bool(y)",
        "loss = float(y)\nacc.append(loss)\nassert loss >= 0",
        "if float(y) > 10:\n    msg = 'high'\n    print(msg)",
        "acc += float(y)\nif acc > n:\n    tag = 'x'\n    print(tag)",
        "v = e[i].item()\nif v > 0:\n    break",
        "if e[i].item() > 0:\n    break",
        "n = update(n, np.asarray(y))\nif n is None:\n    break",
        "for b in names:\n    m = float(y)\n    acc.append(m)\nm = n\nif m > 0:\n    break",
    ],
)
def test_transfer_that_can_move(body: str) -> None:
    assert count(body) == 1


@pytest.mark.parametrize(
    "header",
    ["for i in range(n - 1, -1, -1):", "for i in range(0, n, 1):"],
)
def test_a_range_that_does_not_skip_is_not_chunking(header: str) -> None:
    assert count("acc.append(np.asarray(y))", header) == 1


def test_only_the_innermost_loop_decides_about_chunks() -> None:
    assert (
        count("for j in range(n):\n    acc.append(np.asarray(y))", "for i in range(0, n, 8):") == 1
    )
    assert count("for j in range(0, n, 8):\n    acc.append(np.asarray(y))") == 0


def test_tuple_targets_are_matched_by_position() -> None:
    assert count("a, c = float(y), float(y)\nout.append(c)\nif a > 0:\n    break") == 1
