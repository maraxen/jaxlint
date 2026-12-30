# jaxlint-expect: none
"""JL024 negatives: keys split or folded before each draw, or drawn from on exclusive paths."""

from jax import random


def _split_each_pass(key, n):
    for _ in range(n):
        key, sub = random.split(key)
        x = random.normal(sub)
    return x


def _exclusive_branches(key, c):
    if c:
        x = random.normal(key)
    else:
        x = random.uniform(key)
    return x


def _return_on_one_path(key, c):
    if c:
        return random.normal(key)
    return random.uniform(key)


def _fold_in_per_index(key):
    return random.normal(random.fold_in(key, 0)), random.normal(random.fold_in(key, 1))


def _split_then_iterate(key, n):
    total = 0.0
    for k in random.split(key, n):
        total = total + random.normal(k)
    return total


def _subscripted_keys(keys):
    return random.normal(keys[0]), random.normal(keys[1])


def _lambda_parameters():
    f = lambda key: random.normal(key)  # noqa: E731
    g = lambda key: random.uniform(key)  # noqa: E731
    return f, g
