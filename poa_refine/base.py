"""Unchanged references and fresh masks, split by distinct input tuples."""

from functools import lru_cache
from pathlib import Path

import numpy as np

from poa_typical.base import data, group, index, inner, partitions, typical
from poa_typical.resplit import SEEDS, make

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
MODELS = HERE / "models"
FRESH = 732401
DEV = 32671


@lru_cache(maxsize=1)
def tasks():
    table = dict(index())
    for seed in SEEDS:
        table[f"ward_{seed}"] = make(seed)
    for r in range(20):
        for k, a, b in partitions(np.arange(98), FRESH + r):
            table[f"fresh_{r:02}_{k}"] = a, b
    for k, (a, b) in table.items():
        assert not np.intersect1d(a, b).size and len(a) + len(b) == 98
    return table


def inner_sets(key):
    return inner(tasks()[key][0], near=group(key) == "near")


def develop(n=20):
    for r in range(n):
        for k, a, b in partitions(index()["fixed"][0], DEV + r):
            yield r, k, a, b


def select(suites):
    return [key for key in tasks() if group(key) in suites or "all" in suites]


def softened(y, a, n):
    return a + 0.30 * np.clip(y - a, -0.10 / np.sqrt(n), 0.10 / np.sqrt(n))


def arrays(ids):
    _, _, x, y, n = data()
    a = typical(ids)
    return x[ids], y[ids], n[ids], a, softened(y[ids], a, n[ids])
