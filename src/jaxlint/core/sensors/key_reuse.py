"""JL024: one ``jax.random`` key consumed twice in a scope (warning, AST only).

Each scope (module, function, class body, lambda) is walked once in evaluation order with a state:
a dict from each name to the first consuming call since that name was last bound. A consuming call
is ``jax.random.split`` or a sampler in ``SAMPLERS`` reached through the module's imports, whose key
is a plain name. A call that finds its key consumed by a different call is reported (R1). A call
that finds its key consumed by itself is reported (R2); that can only happen on a second walk of a
loop body, so the loop walk, not a list of special cases, produces R2.

A statement maps a state to the next state, or to ``None`` when control cannot go on. Branches walk
copies of the state and join by union. ``break`` and ``continue`` states go to the innermost loop
frame. Scopes do not see each other's consumption, so nested functions and lambdas are walked on
their own.
"""

from __future__ import annotations

import ast
from collections.abc import Callable
from pathlib import Path

from jaxlint.core.diagnostic import Diagnostic, Severity
from jaxlint.core.sensors._jax_names import alias_map, resolve_dotted

RULE_ID = "JL024"

# Public ``jax.random`` samplers whose first parameter is ``key`` (``split`` is listed apart).
SAMPLERS: frozenset[str] = frozenset(
    {
        "ball",
        "bernoulli",
        "beta",
        "binomial",
        "bits",
        "categorical",
        "cauchy",
        "chisquare",
        "choice",
        "dirichlet",
        "double_sided_maxwell",
        "exponential",
        "f",
        "gamma",
        "generalized_normal",
        "geometric",
        "gumbel",
        "laplace",
        "loggamma",
        "logistic",
        "lognormal",
        "maxwell",
        "multinomial",
        "multivariate_normal",
        "normal",
        "orthogonal",
        "pareto",
        "permutation",
        "poisson",
        "rademacher",
        "randint",
        "rayleigh",
        "t",
        "triangular",
        "truncated_normal",
        "uniform",
        "wald",
        "weibull_min",
    }
)
_RANDOM = "jax.random."
_CONSUMERS: frozenset[str] = frozenset({f"{_RANDOM}{name}" for name in (*SAMPLERS, "split")})

_BODY_SCOPES = (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
_DEF_NODES = (ast.FunctionDef, ast.AsyncFunctionDef)
_COMPREHENSIONS = (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)

# state: name -> first consuming call since the name was bound; None when unreachable.
_State = dict[str, ast.Call] | None


def key_reuse_diagnostics(tree: ast.Module, path: Path) -> list[Diagnostic]:
    """JL024 diagnostics for every scope in ``tree``, in source order."""
    walker = _Walker(alias_map(tree), path)
    for node in ast.walk(tree):
        if isinstance(node, ast.Lambda):
            walker.run_expression_scope(node.body)
        elif isinstance(node, _BODY_SCOPES):
            walker.run_body_scope(node.body)
    return sorted(walker.reports.values(), key=lambda d: d.sort_key())


class _Frame:
    """One enclosing loop: its targets, whether this is its second walk, and its jump states."""

    def __init__(self, targets: set[str]) -> None:
        self.targets = targets
        self.repeating = False
        self.breaks: list[dict[str, ast.Call]] = []
        self.continues: list[dict[str, ast.Call]] = []

    def take_continues(self) -> list[dict[str, ast.Call]]:
        taken, self.continues = self.continues, []
        return taken


class _Walker:
    def __init__(self, aliases: dict[str, str], path: Path) -> None:
        self.aliases = aliases
        self.path = path
        self.reports: dict[ast.Call, Diagnostic] = {}
        self._frames: list[_Frame] = []
        self._guards: list[set[str]] = []

    def run_body_scope(self, body: list[ast.stmt]) -> None:
        self._frames, self._guards = [], []
        self._stmts(body, {})

    def run_expression_scope(self, expr: ast.expr) -> None:
        self._frames, self._guards = [], []
        self._expr(expr, {})

    # Statements ---------------------------------------------------------------------------

    def _stmts(self, body: list[ast.stmt], state: _State) -> _State:
        for stmt in body:
            if state is None:
                break
            state = self._stmt(stmt, state)
        return state

    def _stmt(self, node: ast.stmt, state: dict[str, ast.Call]) -> _State:
        if isinstance(node, _DEF_NODES):
            state = self._exprs([*node.decorator_list, *_defaults(node.args)], state)
            state.pop(node.name, None)
            return state
        if isinstance(node, ast.ClassDef):
            state = self._exprs([*node.decorator_list, *node.bases], state)
            state = self._exprs([kw.value for kw in node.keywords], state)
            state.pop(node.name, None)
            return state
        if isinstance(node, ast.Assign):
            state = self._expr(node.value, state)
            for target in node.targets:
                state = self._target(target, state)
            return state
        if isinstance(node, ast.AnnAssign):
            if node.value is None:
                return state
            state = self._expr(node.value, state)
            return self._target(node.target, state)
        if isinstance(node, ast.AugAssign):
            state = self._expr(node.value, state)
            return self._target(node.target, state)
        if isinstance(node, (ast.For, ast.AsyncFor)):
            state = self._expr(node.iter, state)
            return self._loop(
                state,
                lambda s: self._target(node.target, s),
                node.body,
                node.orelse,
                targets=_names_in(node.target),
                exit_after_head=False,
            )
        if isinstance(node, ast.While):
            return self._loop(
                state,
                lambda s: self._expr(node.test, s),
                node.body,
                node.orelse,
                targets=set(),
                exit_after_head=True,
            )
        if isinstance(node, ast.If):
            state = self._expr(node.test, state)
            self._guards.append(_names_equal_to_constant(node.test))
            then = self._stmts(node.body, dict(state))
            self._guards.pop()
            other = self._stmts(node.orelse, dict(state))
            return _join_all([then, other])
        if isinstance(node, (ast.With, ast.AsyncWith)):
            for item in node.items:
                state = self._expr(item.context_expr, state)
                if item.optional_vars is not None:
                    state = self._target(item.optional_vars, state)
            return self._stmts(node.body, state)
        if isinstance(node, (ast.Try, ast.TryStar)):
            return self._try(node, state)
        if isinstance(node, ast.Match):
            return self._match(node, state)
        if isinstance(node, ast.Return):
            if node.value is not None:
                self._expr(node.value, state)
            return None
        if isinstance(node, ast.Raise):
            self._exprs([x for x in (node.exc, node.cause) if x is not None], state)
            return None
        if isinstance(node, (ast.Break, ast.Continue)):
            if self._frames:
                frame = self._frames[-1]
                target = frame.breaks if isinstance(node, ast.Break) else frame.continues
                target.append(dict(state))
            return None
        if isinstance(node, ast.Assert):
            state = self._expr(node.test, state)
            return self._exprs([node.msg] if node.msg is not None else [], state)
        if isinstance(node, ast.Delete):
            for target in node.targets:
                state = self._target(target, state)
            return state
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                if alias.name == "*":
                    continue
                if isinstance(node, ast.Import):
                    bound = alias.asname or alias.name.split(".", 1)[0]
                else:
                    bound = alias.asname or alias.name
                state.pop(bound, None)
            return state
        # ``type X = ...`` binds X. ast.TypeAlias only exists from Python 3.12, so match by name.
        alias_name = getattr(node, "name", None)
        if type(node).__name__ == "TypeAlias" and isinstance(alias_name, ast.Name):
            state.pop(alias_name.id, None)
            return state
        if isinstance(node, ast.Expr):
            return self._expr(node.value, state)
        if isinstance(node, (ast.Pass, ast.Global, ast.Nonlocal)):
            return state
        # Anything else: walk the expressions it contains, in order.
        return self._exprs(_child_exprs(node), state)

    def _loop(
        self,
        state: dict[str, ast.Call],
        head: Callable[[dict[str, ast.Call]], dict[str, ast.Call]],
        body: list[ast.stmt],
        orelse: list[ast.stmt],
        *,
        targets: set[str],
        exit_after_head: bool,
    ) -> _State:
        """Walk a loop: the body once, then once more from its loop-back state (finds R2).

        The loop is assumed to run at least once. ``exit_after_head`` marks ``while``, whose exit
        happens after the test; ``for`` exits from the loop-back state. A second walk is skipped
        when the loop-back state equals the entry state, since it would repeat the first walk.
        """
        entry = dict(state)
        frame = _Frame(targets)
        self._frames.append(frame)
        try:
            after_head = head(dict(state))
            exit_state = dict(after_head) if exit_after_head else None
            loop_back = _join_all([self._stmts(body, after_head), *frame.take_continues()])
            if loop_back is not None and loop_back != entry:
                frame.repeating = True
                after_head = head(dict(loop_back))
                if exit_after_head:
                    exit_state = dict(after_head)
                loop_back = _join_all([self._stmts(body, after_head), *frame.take_continues()])
        finally:
            self._frames.pop()
        exit_base = exit_state if exit_after_head else loop_back
        if orelse:
            start = exit_base if exit_base is not None else dict(entry)
            exit_base = self._stmts(orelse, dict(start))
        result = _join_all([exit_base, *frame.breaks])
        return result if result is not None else dict(entry)

    def _try(self, node: ast.Try | ast.TryStar, state: dict[str, ast.Call]) -> _State:
        before = dict(state)
        body_out = self._stmts(node.body, dict(state))
        outs = [self._stmts(node.orelse, body_out)]
        for handler in node.handlers:
            hstate = dict(before)
            if handler.type is not None:
                hstate = self._expr(handler.type, hstate)
            if handler.name:
                hstate.pop(handler.name, None)
            outs.append(self._stmts(handler.body, hstate))
        merged = _join_all(outs)
        if not node.finalbody:
            return merged
        if merged is None:
            self._stmts(node.finalbody, dict(before))
            return None
        return self._stmts(node.finalbody, merged)

    def _match(self, node: ast.Match, state: dict[str, ast.Call]) -> _State:
        state = self._expr(node.subject, state)
        outs: list[_State] = []
        catch_all = False
        for case in node.cases:
            cstate = self._pattern(case.pattern, dict(state))
            if case.guard is not None:
                cstate = self._expr(case.guard, cstate)
            by_value = isinstance(case.pattern, (ast.MatchValue, ast.MatchSingleton))
            subject = node.subject
            named = by_value and isinstance(subject, ast.Name)
            self._guards.append(_names_in(subject) if named else set())
            outs.append(self._stmts(case.body, cstate))
            self._guards.pop()
            if case.guard is None and _is_catch_all(case.pattern):
                catch_all = True
        if not catch_all:
            outs.append(dict(state))
        return _join_all(outs)

    def _pattern(self, pattern: ast.pattern, state: dict[str, ast.Call]) -> dict[str, ast.Call]:
        for node in ast.walk(pattern):
            if isinstance(node, (ast.MatchAs, ast.MatchStar)) and node.name:
                state.pop(node.name, None)
            elif isinstance(node, ast.MatchMapping) and node.rest:
                state.pop(node.rest, None)
            elif isinstance(node, ast.MatchValue):
                state = self._expr(node.value, state)
        return state

    # Targets and expressions --------------------------------------------------------------

    def _target(self, node: ast.expr, state: dict[str, ast.Call]) -> dict[str, ast.Call]:
        """Bind an assignment target: names are cleared; sub-expressions are walked."""
        if isinstance(node, ast.Name):
            state.pop(node.id, None)
            return state
        if isinstance(node, (ast.Tuple, ast.List)):
            for elt in node.elts:
                state = self._target(elt, state)
            return state
        if isinstance(node, ast.Starred):
            return self._target(node.value, state)
        return self._exprs(_child_exprs(node), state)

    def _exprs(self, nodes: list[ast.expr], state: dict[str, ast.Call]) -> dict[str, ast.Call]:
        for node in nodes:
            state = self._expr(node, state)
        return state

    def _expr(self, node: ast.expr, state: dict[str, ast.Call]) -> dict[str, ast.Call]:
        if isinstance(node, ast.Call):
            return self._call(node, state)
        if isinstance(node, ast.Lambda):
            # The body is a scope of its own; its defaults belong to this one.
            return self._exprs(_defaults(node.args), state)
        if isinstance(node, ast.IfExp):
            state = self._expr(node.test, state)
            # The arms are exclusive: each starts from the state after the test.
            body_state = self._expr(node.body, dict(state))
            else_state = self._expr(node.orelse, dict(state))
            return _union(body_state, else_state)
        if isinstance(node, _COMPREHENSIONS):
            return self._comprehension(node, state)
        if isinstance(node, ast.NamedExpr):
            state = self._expr(node.value, state)
            return self._target(node.target, state)
        return self._exprs(_child_exprs(node), state)

    def _call(self, node: ast.Call, state: dict[str, ast.Call]) -> dict[str, ast.Call]:
        state = self._expr(node.func, state)
        state = self._exprs(node.args, state)
        state = self._exprs([kw.value for kw in node.keywords], state)
        if resolve_dotted(node.func, self.aliases) not in _CONSUMERS:
            return state
        key = _key_name(node)
        if key is None:
            return state
        first = state.get(key.id)
        if first is None:
            state[key.id] = node
        elif node not in self.reports and not (first is node and self._runs_once()):
            self.reports[node] = self._diagnostic(node, key.id, first)
        return state

    def _runs_once(self) -> bool:
        """True when the loop being repeated picks this code by ``target == constant``.

        ``for name in names: if name == "a": draw(key)`` draws once per loop, not on every pass.
        The innermost loop on its second walk is the one that brought the call back to itself.
        """
        for frame in reversed(self._frames):
            if frame.repeating:
                return any(frame.targets & names for names in self._guards)
        return False

    def _comprehension(
        self,
        node: ast.ListComp | ast.SetComp | ast.GeneratorExp | ast.DictComp,
        state: dict[str, ast.Call],
    ) -> dict[str, ast.Call]:
        """Walk a comprehension like a loop body; its targets are local to it."""
        generators = node.generators
        state = self._expr(generators[0].iter, state)
        bound = {name for gen in generators for name in _names_in(gen.target)}
        outer = {name: state[name] for name in bound if name in state}

        def one_pass(s: dict[str, ast.Call]) -> dict[str, ast.Call]:
            for index, gen in enumerate(generators):
                if index:
                    s = self._expr(gen.iter, s)
                s = self._target(gen.target, s)
                s = self._exprs(gen.ifs, s)
            if isinstance(node, ast.DictComp):
                return self._exprs([node.key, node.value], s)
            return self._expr(node.elt, s)

        first = one_pass(dict(state))
        result = first
        if first != state:
            frame = _Frame(set())
            frame.repeating = True
            self._frames.append(frame)
            result = one_pass(dict(first))
            self._frames.pop()
        for name in bound:
            if name in outer:
                result[name] = outer[name]
            else:
                result.pop(name, None)
        return result

    # Reporting ----------------------------------------------------------------------------

    def _diagnostic(self, node: ast.Call, name: str, first: ast.Call) -> Diagnostic:
        if first is node:
            message = (
                f"PRNG key `{name}` is used on every pass of this loop; each pass draws the "
                "same values. Use split or fold_in."
            )
        else:
            message = (
                f"PRNG key `{name}` was already used on line {first.lineno}; the draws are "
                "correlated. Use jax.random.split."
            )
        return Diagnostic(
            RULE_ID, Severity.WARNING, message, self.path, node.lineno, node.col_offset
        )


def _key_name(node: ast.Call) -> ast.Name | None:
    """The tracked key: the first positional argument, or ``key=``, when it is a plain name."""
    if node.args:
        arg: ast.expr | None = node.args[0]
    else:
        arg = next((kw.value for kw in node.keywords if kw.arg == "key"), None)
    return arg if isinstance(arg, ast.Name) else None


def _names_in(target: ast.expr) -> set[str]:
    return {n.id for n in ast.walk(target) if isinstance(n, ast.Name)}


def _names_equal_to_constant(test: ast.expr) -> set[str]:
    """Names that ``test`` requires to equal a constant: ``x == "a"``, also inside ``and``."""
    if isinstance(test, ast.BoolOp) and isinstance(test.op, ast.And):
        return {name for value in test.values for name in _names_equal_to_constant(value)}
    if (
        isinstance(test, ast.Compare)
        and len(test.ops) == 1
        and isinstance(test.ops[0], (ast.Eq, ast.Is))
    ):
        sides = [test.left, test.comparators[0]]
        if any(isinstance(side, ast.Constant) for side in sides):
            return {side.id for side in sides if isinstance(side, ast.Name)}
    return set()


def _defaults(args: ast.arguments) -> list[ast.expr]:
    return [*args.defaults, *(d for d in args.kw_defaults if d is not None)]


def _child_exprs(node: ast.AST) -> list[ast.expr]:
    """Direct expression children of ``node``, in field order; keyword values included."""
    out: list[ast.expr] = []
    for child in ast.iter_child_nodes(node):
        if isinstance(child, ast.expr):
            out.append(child)
        elif isinstance(child, ast.keyword):
            out.append(child.value)
    return out


def _is_catch_all(pattern: ast.pattern) -> bool:
    return isinstance(pattern, ast.MatchAs) and pattern.pattern is None


def _before(a: ast.Call, b: ast.Call) -> bool:
    return (a.lineno, a.col_offset) < (b.lineno, b.col_offset)


def _merge(into: dict[str, ast.Call], other: dict[str, ast.Call]) -> None:
    """Union ``other`` into ``into``; a name keeps its earliest consuming call."""
    for name, call in other.items():
        held = into.get(name)
        if held is None or _before(call, held):
            into[name] = call


def _union(first: dict[str, ast.Call], second: dict[str, ast.Call]) -> dict[str, ast.Call]:
    result = dict(first)
    _merge(result, second)
    return result


def _join_all(states: list[_State]) -> _State:
    """Union of the reachable states, or None when every state is unreachable. Always copies."""
    result: dict[str, ast.Call] | None = None
    for state in states:
        if state is None:
            continue
        if result is None:
            result = dict(state)
        else:
            _merge(result, state)
    return result
