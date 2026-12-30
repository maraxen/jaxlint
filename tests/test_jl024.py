"""JL024: one jax.random key consumed twice in a scope (warning, AST only)."""

from __future__ import annotations

import ast
import inspect
import re
import time
from pathlib import Path

import pytest

from jaxlint.core.config import LintConfig
from jaxlint.core.diagnostic import Severity
from jaxlint.core.rules import RULE_FOLLOWUPS, RULES
from jaxlint.core.runner import run_checks
from jaxlint.core.sensors.key_reuse import SAMPLERS, key_reuse_diagnostics

_FIRST_USE = re.compile(r"already used on line (\d+)")
JL_ONLY = frozenset(["JL024"])


def _pairs(src: str) -> list[tuple[int, int]]:
    """Sorted ``(line, first-use line)`` pairs; an R2 report names its own line."""
    diags = key_reuse_diagnostics(ast.parse(src), Path("snippet.py"))
    pairs = []
    for d in diags:
        assert d.rule_id == "JL024"
        m = _FIRST_USE.search(d.message)
        pairs.append((d.line, int(m.group(1)) if m else d.line))
    return sorted(pairs)


def _line(src: str, tag: str) -> int:
    """Line number of the single line in ``src`` that ends with ``# tag``."""
    hits = [i for i, text in enumerate(src.splitlines(), 1) if text.rstrip().endswith(f"# {tag}")]
    assert len(hits) == 1, (tag, hits)
    return hits[0]


# Acceptance 1: flagged, exact (line, first-use line) pairs.


def test_aminx_step_shape_reports_both_draws_after_the_branch_against_the_first_draw() -> None:
    src = """
from jax import random


def _step(key, mode, shape):
    if mode == 0:
        t = random.randint(key, shape, 0, 10)  # first
    elif mode == 1:
        t = random.uniform(key, shape)  # other
    noise = random.normal(key, shape)  # two
    eps = random.normal(key, shape)  # three
    return t, noise, eps
"""
    first = _line(src, "first")
    assert _pairs(src) == sorted([(_line(src, "two"), first), (_line(src, "three"), first)])


def test_aminx_evaluation_step_reports_the_second_draw() -> None:
    src = """
from jax import random


def _evaluate(key, x):
    noise = random.normal(key, x.shape)  # first
    mask = random.bernoulli(key, 0.5, x.shape)  # second
    return noise * mask
"""
    assert _pairs(src) == [(_line(src, "second"), _line(src, "first"))]


def test_split_then_normal_is_flagged_against_the_split() -> None:
    src = """
from jax import random


def _f(key):
    random.split(key)  # split
    return random.normal(key)  # draw
"""
    assert _pairs(src) == [(_line(src, "draw"), _line(src, "split"))]


def test_normal_then_split_is_flagged_against_the_draw() -> None:
    src = """
from jax import random


def _f(key):
    x = random.normal(key)  # draw
    random.split(key)  # split
    return x
"""
    assert _pairs(src) == [(_line(src, "split"), _line(src, "draw"))]


def test_split_twice_is_flagged_against_the_first_split() -> None:
    src = """
from jax import random


def _f(key):
    random.split(key)  # first
    random.split(key)  # second
"""
    assert _pairs(src) == [(_line(src, "second"), _line(src, "first"))]


def test_draw_on_every_pass_of_a_for_loop_is_flagged_on_the_call() -> None:
    src = """
from jax import random


def _f(key, n):
    for _ in range(n):
        random.normal(key)  # draw
"""
    line = _line(src, "draw")
    assert _pairs(src) == [(line, line)]


def test_inner_loop_that_breaks_at_once_still_draws_on_every_outer_pass() -> None:
    src = """
from jax import random


def _f(key, n, m):
    for _ in range(n):
        for _ in range(m):
            x = random.normal(key)  # draw
            break
    return x
"""
    line = _line(src, "draw")
    assert _pairs(src) == [(line, line)]


def test_inner_loop_reusing_a_key_made_in_the_outer_loop_is_flagged() -> None:
    src = """
from jax import random


def _f(key, n, m):
    total = 0.0
    for _ in range(n):
        sub = random.fold_in(key, 1)
        for _ in range(m):
            total = total + random.normal(sub)  # draw
    return total
"""
    line = _line(src, "draw")
    assert _pairs(src) == [(line, line)]


def test_while_test_that_draws_on_every_pass_is_flagged() -> None:
    src = """
from jax import random


def _f(key):
    count = 0
    while random.uniform(key) > 0.5:  # draw
        count += 1
    return count
"""
    line = _line(src, "draw")
    assert _pairs(src) == [(line, line)]


def test_list_comprehension_drawing_on_every_pass_is_flagged() -> None:
    src = """
from jax import random


def _f(key, n):
    values = [random.normal(key) for _ in range(n)]  # draw
    return values
"""
    line = _line(src, "draw")
    assert _pairs(src) == [(line, line)]


def test_comprehension_condition_drawing_on_every_pass_is_flagged() -> None:
    src = """
from jax import random


def _f(key, xs):
    kept = [x for x in xs if random.bernoulli(key)]  # draw
    return kept
"""
    line = _line(src, "draw")
    assert _pairs(src) == [(line, line)]


def test_dict_comprehension_value_drawing_on_every_pass_is_flagged() -> None:
    src = """
from jax import random


def _f(key, r):
    table = {i: random.normal(key) for i in r}  # draw
    return table
"""
    line = _line(src, "draw")
    assert _pairs(src) == [(line, line)]


def test_draw_in_loop_body_that_rebinds_the_key_in_one_branch_is_flagged() -> None:
    src = """
from jax import random


def _f(key, n):
    for _ in range(n):
        x = random.normal(key)  # draw
        if x > 0:
            key, _ = random.split(key)  # split
    return key
"""
    draw = _line(src, "draw")
    split = _line(src, "split")
    assert _pairs(src) == sorted([(draw, draw), (split, draw)])


def test_key_keyword_form_is_flagged() -> None:
    src = """
from jax import random


def _f(key):
    a = random.normal(key=key)  # first
    b = random.uniform(key=key)  # second
    return a, b
"""
    assert _pairs(src) == [(_line(src, "second"), _line(src, "first"))]


def test_module_alias_import_is_resolved() -> None:
    src = """
import jax.random as jr


def _f(key):
    a = jr.normal(key)  # first
    b = jr.uniform(key)  # second
    return a, b
"""
    assert _pairs(src) == [(_line(src, "second"), _line(src, "first"))]


def test_from_import_of_a_sampler_is_resolved() -> None:
    src = """
from jax.random import normal


def _f(key):
    a = normal(key)  # first
    b = normal(key)  # second
    return a, b
"""
    assert _pairs(src) == [(_line(src, "second"), _line(src, "first"))]


# Acceptance 2: silent.

SILENT_SNIPPETS: dict[str, str] = {
    "split_before_each_draw_in_and_out_of_loop": """
from jax import random


def _f(key, n):
    key, sub = random.split(key)
    x = random.normal(sub)
    for _ in range(n):
        key, sub = random.split(key)
        x = x + random.normal(sub)
    key, sub = random.split(key)
    return x + random.uniform(sub)
""",
    "if_else_draws_from_the_same_key": """
from jax import random


def _f(key, c):
    if c:
        x = random.normal(key)
    else:
        x = random.uniform(key)
    return x
""",
    "if_returns_then_draw_after": """
from jax import random


def _f(key, c):
    if c:
        return random.normal(key)
    return random.uniform(key)
""",
    "nested_if_else_both_return_then_draw": """
from jax import random


def _f(key, a, b):
    if a:
        if b:
            return random.normal(key)
        else:
            return random.uniform(key)
    return random.bernoulli(key)
""",
    "conditional_expression_arms_are_exclusive": """
from jax import random


def _f(key, c):
    return random.normal(key) if c else random.uniform(key)
""",
    "loop_return_under_if_only": """
from jax import random


def _f(key, n, c):
    for _ in range(n):
        if c:
            return random.normal(key)
""",
    "loop_draw_then_break_under_if": """
from jax import random


def _f(key, n, c):
    for _ in range(n):
        if c:
            x = random.normal(key)
            break
    return x
""",
    "loop_body_always_returns": """
from jax import random


def _f(key, n):
    for _ in range(n):
        return random.normal(key)
""",
    "two_lambdas_with_the_same_parameter": """
from jax import random

f = lambda key: random.normal(key)  # noqa: E731
g = lambda key: random.uniform(key)  # noqa: E731
""",
    "two_functions_with_the_same_parameter": """
from jax import random


def _f(key):
    return random.normal(key)


def _g(key):
    return random.uniform(key)
""",
    "comprehension_target_shadows_outer_key": """
from jax import random


def _f(root):
    values = [random.normal(key) for key in random.split(root)]
    return values, random.normal(key)
""",
    "fold_in_with_different_data": """
from jax import random


def _f(key):
    return random.normal(random.fold_in(key, 0)), random.normal(random.fold_in(key, 1))
""",
    "for_over_split_keys": """
from jax import random


def _f(key, n):
    for k in random.split(key, n):
        x = random.normal(k)
    return x
""",
    "subscripted_keys_are_not_tracked": """
from jax import random


def _f(keys):
    return random.normal(keys[0]), random.normal(keys[1])
""",
    "numpy_random_is_not_jax": """
import numpy as np


def _f(key):
    return np.random.normal(key), np.random.uniform(key)
""",
    "non_jax_function_taking_key": """
from jax import random


def _model(x, key=None):
    return x


def _f(x, key):
    return _model(x, key=key), random.normal(key)
""",
    "try_return_except_return": """
from jax import random


def _f(key):
    try:
        return random.normal(key)
    except ValueError:
        return random.uniform(key)
""",
}


@pytest.mark.parametrize("name", sorted(SILENT_SNIPPETS))
def test_silent_pattern(name: str) -> None:
    assert _pairs(SILENT_SNIPPETS[name]) == []


# Acceptance 3: every ast.stmt subclass of the running interpreter.

STMT_SNIPPETS: dict[str, str] = {
    "FunctionDef": "def f(x):\n    return x\n",
    "AsyncFunctionDef": "async def f(x):\n    await x\n",
    "ClassDef": "class C:\n    attr = 1\n",
    "Return": "def f(x):\n    return x\n",
    "Delete": "del x\n",
    "Assign": "x = 1\n",
    "TypeAlias": "type X = int\n",
    "AugAssign": "x += 1\n",
    "AnnAssign": "x: int = 1\n",
    "For": "for i in x:\n    pass\n",
    "AsyncFor": "async def f():\n    async for i in x:\n        pass\n",
    "While": "while x:\n    pass\n",
    "If": "if x:\n    pass\n",
    "With": "with x as y:\n    pass\n",
    "AsyncWith": "async def f():\n    async with x as y:\n        pass\n",
    "Match": "match x:\n    case 1:\n        pass\n",
    "Raise": "raise ValueError\n",
    "Try": "try:\n    pass\nexcept E:\n    pass\n",
    "TryStar": "try:\n    pass\nexcept* E:\n    pass\n",
    "Assert": "assert x\n",
    "Import": "import os\n",
    "ImportFrom": "from os import path\n",
    "Global": "def f():\n    global x\n",
    "Nonlocal": "def f():\n    y = 1\n\n    def g():\n        nonlocal y\n\n    return g\n",
    "Expr": "x\n",
    "Pass": "pass\n",
    "Break": "for i in x:\n    break\n",
    "Continue": "for i in x:\n    continue\n",
}


def _stmt_classes() -> list[type[ast.stmt]]:
    found = {
        obj
        for obj in vars(ast).values()
        if isinstance(obj, type) and issubclass(obj, ast.stmt) and obj is not ast.stmt
    }
    return sorted(found, key=lambda cls: cls.__name__)


def test_every_stmt_subclass_has_a_snippet() -> None:
    missing = [c.__name__ for c in _stmt_classes() if c.__name__ not in STMT_SNIPPETS]
    assert not missing, f"no JL024 snippet for ast.stmt subclasses: {missing}"


@pytest.mark.parametrize("cls", _stmt_classes(), ids=lambda cls: cls.__name__)
def test_stmt_snippet_runs_without_crash(cls: type[ast.stmt]) -> None:
    snippet = STMT_SNIPPETS[cls.__name__]
    tree = ast.parse(snippet)
    assert any(isinstance(node, cls) for node in ast.walk(tree)), "snippet must contain the node"
    key_reuse_diagnostics(tree, Path("snippet.py"))


# Acceptance 4: the sampler list, checked against the installed JAX.


@pytest.mark.unit
@pytest.mark.needs_jax
def test_sampler_list_plus_split_matches_installed_jax() -> None:
    key_first: set[str] = set()
    pytest.importorskip("jax")
    import jax.random as jax_random

    for name in dir(jax_random):
        if name.startswith("_"):
            continue
        obj = getattr(jax_random, name)
        if inspect.isclass(obj) or not callable(obj):
            continue
        try:
            params = list(inspect.signature(obj).parameters)
        except (TypeError, ValueError):
            continue
        if params and params[0] == "key":
            key_first.add(name)
    assert SAMPLERS | {"split"} == key_first - {"fold_in", "clone"}


# Messages, registration and the rest of the pipeline.


def test_messages_name_the_first_use_and_the_fix() -> None:
    src = """
from jax import random


def _f(key):
    random.split(key)  # split
    return random.normal(key)  # draw


def _g(key, n):
    for _ in range(n):
        random.uniform(key)  # loop
"""
    diags = key_reuse_diagnostics(ast.parse(src), Path("snippet.py"))
    by_line = {d.line: d for d in diags}
    split = _line(src, "split")
    draw = _line(src, "draw")
    loop = _line(src, "loop")
    assert by_line[draw].message == (
        f"PRNG key `key` was already used on line {split}; "
        "the draws are correlated. Use jax.random.split."
    )
    assert by_line[loop].message == (
        "PRNG key `key` is used on every pass of this loop; each pass draws the same values. "
        "Use split or fold_in."
    )
    assert all(d.severity is Severity.WARNING for d in diags)


def test_rule_is_registered_as_warning_with_followup() -> None:
    entries = {rid: sev for rid, sev, _ in RULES}
    assert entries["JL024"] is Severity.WARNING
    text = RULE_FOLLOWUPS["JL024"]
    assert "jax_debug_key_reuse" in text
    assert "# jaxlint: ignore[JL024]" in text


def test_inline_ignore_suppresses_a_deliberate_reuse(tmp_path: Path) -> None:
    path = tmp_path / "common_random.py"
    path.write_text(
        "from jax import random\n\n\n"
        "def _f(key):\n"
        "    a = random.normal(key)\n"
        "    b = random.normal(key)  # jaxlint: ignore[JL024]\n"
        "    return a, b\n",
        encoding="utf-8",
    )
    diags = run_checks([path], cfg=LintConfig(select=JL_ONLY), perf=True, doc=False, mathjx=False)
    assert [d.line for d in diags if d.rule_id == "JL024"] == []


# Fixtures (flagged, and the negatives) and the rest of the sibling-rule checks.


def _expect(path: Path) -> str:
    first = path.read_text(encoding="utf-8").splitlines()[0]
    m = re.fullmatch(r"# jaxlint-expect: (.+)", first)
    assert m, f"{path}: first line must be a '# jaxlint-expect: ...' header"
    ids = {i.strip() for i in m.group(1).split(",")}
    return "JL024" if "JL024" in ids else "none"


def test_positive_fixture_flags_exactly_the_marked_lines(fixtures_dir: Path) -> None:
    p = fixtures_dir / "jl024_key_reuse.py"
    assert _expect(p) == "JL024"
    marked = {
        i
        for i, line in enumerate(p.read_text(encoding="utf-8").splitlines(), start=1)
        if line.rstrip().endswith("# flag")
    }
    diags = run_checks([p], cfg=LintConfig(select=JL_ONLY), perf=True, doc=False, mathjx=False)
    assert {d.line for d in diags if d.rule_id == "JL024"} == marked


def test_negative_fixture_is_silent(fixtures_dir: Path) -> None:
    p = fixtures_dir / "jl024_no_flag.py"
    assert _expect(p) == "none"
    diags = run_checks([p], cfg=LintConfig(select=JL_ONLY), perf=True, doc=False, mathjx=False)
    assert [d for d in diags if d.rule_id == "JL024"] == []


def test_nested_loops_six_deep_finish_well_under_a_second() -> None:
    depth = 6
    lines = ["from jax import random", "", "", "def _f(key, n):", "    total = 0.0"]
    for level in range(depth):
        pad = "    " * (level + 1)
        lines.append(f"{pad}for _ in range(n):")
        lines.append(f"{pad}    k{level} = random.fold_in(key, {level})")
        lines.append(f"{pad}    total = total + random.normal(k{level})")
    body = "    " * (depth + 1)
    lines.extend(f"{body}total = total + {i}.0" for i in range(40))
    lines.append("    return total")
    tree = ast.parse("\n".join(lines) + "\n")
    start = time.perf_counter()
    diags = key_reuse_diagnostics(tree, Path("nested.py"))
    elapsed = time.perf_counter() - start
    assert diags == []
    assert elapsed < 0.5, f"six-deep nested loops took {elapsed:.3f}s"


# --- draws guarded by an equality test on the loop variable run once per loop -------------------

_GUARD_HEAD = "import jax\ndef f(key, n, names, xs):\n"


@pytest.mark.unit
@pytest.mark.parametrize(
    "body",
    [
        "    for name in names:\n        if name == 'a':\n            x = jax.random.normal(key)\n",
        "    for i in range(n):\n        if i == 0 and n > 1:\n            x = jax.random.normal(key)\n",
        "    for i, name in enumerate(names):\n        if name == 'b':\n            pass\n"
        "        elif 'a' == name:\n            x = jax.random.normal(key)\n",
        "    for name in names:\n        match name:\n            case 'a':\n"
        "                x = jax.random.normal(key)\n",
    ],
)
def test_draw_guarded_by_loop_variable_is_silent(body: str) -> None:
    assert _messages(_GUARD_HEAD + body) == []


@pytest.mark.unit
@pytest.mark.parametrize(
    ("body", "line"),
    [
        # two branches use one key on different passes
        (
            "    for name in names:\n        if name == 'a':\n            x = jax.random.normal(key)\n"
            "        elif name == 'b':\n            x = jax.random.uniform(key)\n",
            7,
        ),
        # guarded in the inner loop, but the outer loop repeats it
        (
            "    for x in xs:\n        for name in names:\n            if name == 'a':\n"
            "                y = jax.random.normal(key)\n",
            6,
        ),
        # the guard is not on the loop variable, or is not an equality with a constant
        ("    for name in names:\n        if n == 1:\n            x = jax.random.normal(key)\n", 5),
        ("    for i in range(n):\n        if i != 0:\n            x = jax.random.normal(key)\n", 5),
        (
            "    for i in range(n):\n        if i == 0 or n:\n            x = jax.random.normal(key)\n",
            5,
        ),
        # the else branch runs on every other pass
        (
            "    for i in range(n):\n        if i == 0:\n            pass\n        else:\n"
            "            x = jax.random.normal(key)\n",
            7,
        ),
    ],
)
def test_other_guards_still_flag(body: str, line: int) -> None:
    assert line in [ln for ln, _ in _messages(_GUARD_HEAD + body)]


def _messages(src: str) -> list[tuple[int, str]]:
    from jaxlint.core.sensors.key_reuse import key_reuse_diagnostics

    return [(d.line, d.message) for d in key_reuse_diagnostics(ast.parse(src), Path("m.py"))]


# --- review of 2026-12-30: one case per finding ----------------------------------------------------

_DRAW = "x = jax.random.normal(key)"


@pytest.mark.unit
@pytest.mark.parametrize(
    "body",
    [
        "for i in range(n):\n    x = jax.random.normal(key) if i == 0 else 0.0",
        "for i in range(n):\n    x = 0.0 if i != 0 else jax.random.normal(key)",
        "for i in range(n):\n    x = i == 0 and jax.random.normal(key)",
        "for i in range(n):\n    x = i != 0 or jax.random.normal(key)",
        "x = [jax.random.normal(key) for i in range(n) if i == 0]",
        "x = [jax.random.normal(key) if i == 0 else 0 for i in range(n)]",
        f"for i in range(n):\n    if i != 0:\n        continue\n    {_DRAW}",
        f"for i in range(n):\n    if i == 0:\n        pass\n    else:\n        continue\n    {_DRAW}",
        f"for i in range(n):\n    if i != 0:\n        pass\n    else:\n        {_DRAW}",
        f"for i in range(n):\n    if not (i != 0):\n        {_DRAW}",
        f"for i in range(-n, 0):\n    if i == -1:\n        {_DRAW}",
        f"for i in range(n):\n    if i == n - 1:\n        {_DRAW}",
        f"for i in range(n):\n    if i == len(xs) - 1:\n        {_DRAW}",
        f"for m in xs:\n    if m is names.A:\n        {_DRAW}",
        f"for i in range(n):\n    match i:\n        case _ if i == 0:\n            {_DRAW}",
        # two exclusive draws under one guard
        "for i in range(n):\n    if i == 0:\n        if n:\n            x = jax.random.normal(key)\n"
        "        else:\n            x = jax.random.uniform(key)",
        "for i in range(n):\n    if i == 0:\n        if n:\n            return jax.random.normal(key)\n"
        "        x = jax.random.uniform(key)",
        # `finally` runs before the jump leaves the try statement
        "for i in range(n):\n    try:\n        x = jax.random.normal(key)\n        continue\n"
        "    finally:\n        key = jax.random.fold_in(key, i)",
        "for i in range(n):\n    try:\n        x = jax.random.normal(key)\n        break\n"
        "    finally:\n        key = jax.random.fold_in(key, i)\ny = jax.random.normal(key)",
        # the return and the later draw are exclusive
        "try:\n    if n:\n        return jax.random.normal(key)\nfinally:\n    pass\n" + _DRAW,
        # a handler starts from the state before the try body
        "try:\n    x = jax.random.normal(key)\nexcept ValueError:\n    x = jax.random.uniform(key)",
        # a catch-all match leaves no path that skips every case
        "x = jax.random.normal(key)\nmatch n:\n    case 0:\n        key = names.a\n    case _:\n"
        "        key = names.b\ny = jax.random.normal(key)",
        # a def rebinds its name
        "x = jax.random.normal(key)\ndef key():\n    pass\ny = jax.random.normal(key)",
    ],
)
def test_reviewed_silent_cases(body: str) -> None:
    assert _messages(_in_function(body)) == []


@pytest.mark.unit
@pytest.mark.parametrize(
    ("body", "line"),
    [
        # the guard is outside the loop that repeats the draw
        (f"if n == 0:\n    for n in xs:\n        {_DRAW}", 5),
        (f"match n:\n    case 0:\n        for n in xs:\n            {_DRAW}", 6),
        (f"for i in xs:\n    if i == 0:\n        for j in xs:\n            {_DRAW}", 6),
        # the guard's name or its other side changes inside the loop
        (f"for i in xs:\n    i = 0\n    if i == 0:\n        {_DRAW}", 6),
        (f"for i in xs:\n    n = i\n    if i == n:\n        {_DRAW}", 6),
        (f"for i in xs:\n    if i == names():\n        {_DRAW}", 5),
        # many items can equal True
        (f"for flag in xs:\n    if flag == True:\n        {_DRAW}", 5),
        # two draws in one pass, and two guards with different values
        (f"for i in xs:\n    if i == 0:\n        x = jax.random.uniform(key)\n        {_DRAW}", 6),
        (
            f"for i in xs:\n    if i == 0:\n        x = jax.random.uniform(key)\n    elif i == 1:\n        {_DRAW}",
            7,
        ),
        # an early exit that does not pin the target
        (f"for i in xs:\n    if i == 0:\n        continue\n    {_DRAW}", 6),
        # `finally` after a return or a jump
        ("try:\n    return jax.random.normal(key)\nfinally:\n    " + _DRAW, 6),
        (
            "for i in xs:\n    try:\n        x = jax.random.normal(key)\n        break\n"
            "    finally:\n        y = jax.random.uniform(key)",
            8,
        ),
        ("try:\n    raise ValueError\nfinally:\n    x = jax.random.normal(key)\n    " + _DRAW, 7),
        ("try:\n    x = jax.random.normal(key)\nfinally:\n    " + _DRAW, 6),
        # both arms of a conditional expression reach what follows
        ("x = jax.random.normal(key) if n else 0\n" + _DRAW, 4),
        ("x = 0 if n else jax.random.normal(key)\n" + _DRAW, 4),
        # a comprehension target hides the outer name only inside the comprehension
        ("x = jax.random.normal(key)\ny = [key for key in xs]\n" + _DRAW, 5),
        # the while test runs again before the loop ends
        ("while jax.random.normal(key) > n:\n    key = names.a\n" + _DRAW, 5),
        # loop else, continue, and a match with no catch-all
        ("for i in xs:\n    pass\nelse:\n    x = jax.random.normal(key)\n" + _DRAW, 7),
        (f"for i in xs:\n    if n:\n        {_DRAW}\n        continue\n    key = names.a", 5),
        (
            "x = jax.random.normal(key)\nmatch n:\n    case 0:\n        key = names.a\n" + _DRAW,
            7,
        ),
        ("g = lambda key: jax.random.normal(key) + jax.random.normal(key)", 3),
    ],
)
def test_reviewed_flagged_cases(body: str, line: int) -> None:
    assert [ln for ln, _ in _messages(_in_function(body))] == [line]


def _in_function(body: str) -> str:
    indented = "".join(f"    {ln}\n" for ln in body.split("\n"))
    return f"import jax\ndef f(key, n, names, xs):\n{indented}"
