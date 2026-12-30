"""JL001 scatter+gather: fire only on an immediate read of a scatter into an existing array (issue #26)."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from jaxlint.core.sensors.scatter_gather import scatter_gather_diagnostics

_PATH = Path("m.py")


def _jl001(src: str) -> list:
    tree = ast.parse(src)
    return [d for d in scatter_gather_diagnostics(tree, _PATH) if d.rule_id == "JL001"]


@pytest.mark.unit
def test_canonical_fixture_still_fires(fixtures_dir: Path) -> None:
    p = fixtures_dir / "jl001_scatter_gather.py"
    diags = _jl001(p.read_text(encoding="utf-8"))
    assert len(diags) == 1
    assert "'h'" in diags[0].message


@pytest.mark.unit
def test_build_then_index_fixture_emits_no_jl001(fixtures_dir: Path) -> None:
    p = fixtures_dir / "jl001_build_then_index_no_flag.py"
    assert _jl001(p.read_text(encoding="utf-8")) == []


@pytest.mark.unit
def test_same_expression_form_fires() -> None:
    src = "def f(h, i, v, j):\n    return h.at[i].set(v)[j]\n"
    diags = _jl001(src)
    assert len(diags) == 1
    assert "'h'" in diags[0].message


@pytest.mark.unit
def test_attribute_base_fires_and_message_names_it() -> None:
    src = "def f(self, i, v):\n    y = self.h.at[i].set(v)\n    return y[0]\n"
    diags = _jl001(src)
    assert len(diags) == 1
    assert "self.h" in diags[0].message


@pytest.mark.unit
def test_attribute_self_update_is_exempt() -> None:
    src = "def f(self, i, v):\n    self.h = self.h.at[i].set(v)\n    return self.h[0]\n"
    assert _jl001(src) == []


@pytest.mark.unit
def test_message_never_contains_none(fixtures_dir: Path) -> None:
    srcs = [
        (fixtures_dir / "jl001_scatter_gather.py").read_text(encoding="utf-8"),
        "def f(h, i, v, j):\n    return h.at[i].set(v)[j]\n",
        "def f(self, i, v):\n    y = self.h.at[i].set(v)\n    return y[0]\n",
    ]
    messages = [d.message for src in srcs for d in _jl001(src)]
    assert messages
    assert all("None" not in m for m in messages)


@pytest.mark.unit
def test_next_statement_at_set_on_target_does_not_fire() -> None:
    src = "def f(h, i, v, k, w):\n    y = h.at[i].set(v)\n    return y.at[k].set(w)\n"
    assert _jl001(src) == []


@pytest.mark.unit
def test_read_two_statements_later_does_not_fire() -> None:
    src = "def f(h, i, v):\n    y = h.at[i].set(v)\n    z = 1.0\n    return y[0] + z\n"
    assert _jl001(src) == []


@pytest.mark.unit
def test_read_inside_directly_following_def_does_not_fire() -> None:
    src = (
        "def f(h, i, v):\n"
        "    y = h.at[i].set(v)\n"
        "    def g(k):\n"
        "        return y[k]\n"
        "    return g\n"
    )
    assert _jl001(src) == []


@pytest.mark.unit
@pytest.mark.parametrize(
    "src",
    [
        "def f(n, order):\n    inv = jnp.empty(n).at[order].set(0)\n    return inv[order]\n",
        "def f(size, g, s):\n    out = jnp.zeros_like(size).at[g].set(s)\n    return out[g]\n",
        "def f(remove, order):\n    r = remove[order].at[0].set(False)\n    return r[order]\n",
        "def f(x, a, b):\n    y = x.at[a].set(x).at[b].set(x)\n    return y[0]\n",
        "def f(x, a, b):\n    return x.at[a].set(x).at[b].set(x)[0]\n",
    ],
)
def test_call_subscript_and_chained_bases_do_not_fire(src: str) -> None:
    assert _jl001(src) == []


@pytest.mark.unit
@pytest.mark.parametrize(
    "stmt",
    [
        "if y[0] > 0:\n        pass",
        "while y[0] > 0:\n        break",
        "for a in y[w]:\n        pass",
        "with ctx(y[0]):\n        pass",
    ],
)
def test_read_in_next_compound_header_fires(stmt: str) -> None:
    src = f"def f(h, i, v, w, ctx):\n    y = h.at[i].set(v)\n    {stmt}\n"
    assert len(_jl001(src)) == 1


@pytest.mark.unit
def test_read_only_in_next_compound_body_does_not_fire() -> None:
    src = "def f(h, i, v, c):\n    y = h.at[i].set(v)\n    if c:\n        return y[0]\n"
    assert _jl001(src) == []
