# jaxlint-expect: JL024
"""JL024 positives: one PRNG key drawn from twice without a split or fold_in in between."""

from jax import random


def _train_step(key, mode, shape):
    if mode == 0:
        t = random.randint(key, shape, 0, 10)
    elif mode == 1:
        t = random.uniform(key, shape)
    noise = random.normal(key, shape)  # flag
    eps = random.normal(key, shape)  # flag
    return t, noise, eps


def _evaluate(key, x):
    noise = random.normal(key, x.shape)
    mask = random.bernoulli(key, 0.5, x.shape)  # flag
    return noise * mask


def _split_then_draw(key):
    random.split(key)
    return random.normal(key)  # flag


def _draw_then_split(key):
    x = random.normal(key)
    random.split(key)  # flag
    return x


def _loop_draw(key, n):
    for _ in range(n):
        random.normal(key)  # flag


def _loop_inner_break(key, n, m):
    for _ in range(n):
        for _ in range(m):
            x = random.normal(key)  # flag
            break
    return x


def _while_draw(key):
    count = 0
    while random.uniform(key) > 0.5:  # flag
        count += 1
    return count


def _comprehension_draw(key, n):
    return [random.normal(key) for _ in range(n)]  # flag


def _rebind_in_one_branch(key, n):
    for _ in range(n):
        x = random.normal(key)  # flag
        if x > 0:
            key, _ = random.split(key)  # flag
    return key


def _keyword_form(key):
    a = random.normal(key=key)
    b = random.uniform(key=key)  # flag
    return a, b
