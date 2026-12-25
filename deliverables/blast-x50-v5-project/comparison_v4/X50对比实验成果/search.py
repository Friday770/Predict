"""Compare optimizers using the same split, same 12 initial points and 240 unique queries."""

from math import cos, exp, pi

import numpy as np

from poa_typical.base import SEED
from poa_typical.pelican import BUDGET, INITIAL, SPACE, poa
from src import optimizers as legacy

METHODS = ("POA", "POA-diverse", "PSO", "TPE", "GA", "WOA", "random")
SEEDS = tuple(range(SEED, SEED + 12))
BUDGETS = (12, 60, 120, 240)
assert legacy.SPACE == SPACE and legacy.BUDGET == BUDGET
np.testing.assert_array_equal(legacy.INITIAL, INITIAL)


class Query:
    """Records every new inner query and refuses access above the budget."""

    def __init__(self, loss):
        self._loss = loss
        self.ids = {}

    def __getitem__(self, i):
        i = int(i)
        if i not in self.ids:
            if len(self.ids) >= BUDGET:
                raise RuntimeError("extra inner evaluation")
            self.ids[i] = float(self._loss[i])
        return self.ids[i]


def genetic(f):
    # Elitist (mu+lambda) GA. Tournaments of 3, uniform crossover and per-gene mutation.
    x, y = f.init()
    rng = f.rng
    n, d = x.shape

    def tournament():
        cand = rng.choice(n, 3, replace=False)
        return x[cand[np.argmin(y[cand])]]

    while not f.done():
        kids = []
        scores = []
        for _ in range(n):
            p = tournament()
            u = (
                np.where(rng.random(d) < 0.5, p, tournament())
                if rng.random() < 0.9
                else p.copy()
            )
            for j in np.flatnonzero(rng.random(d) < 1 / d):
                count = int(legacy.SHAPE[j])
                old = int(u[j] * count)
                loc = int(rng.integers(count - 1))
                u[j] = (loc + (loc >= old) + 0.5) / count
            z, v = f.move(u)
            kids.append(z)
            scores.append(v)
            if f.done():
                return
        # Keep the best distinct configurations so clones do not fill the population.
        pop = np.vstack([x, kids])
        loss = np.r_[y, scores]
        seen = set()
        best = []
        for ix in loss.argsort(kind="stable"):
            key = legacy.encode(pop[ix])
            if key not in seen:
                seen.add(key)
                best.append(ix)
                if len(best) == n:
                    break
        assert len(best) == n
        x, y = pop[best], loss[best]


def whale(f):
    # Encircling, random exploration and logarithmic spiral with b=1.
    x, y = f.init()
    rng = f.rng
    n = len(x)
    leader = x[y.argmin()].copy()
    score = float(y.min())
    while not f.done():
        prev = x.copy()
        guide = leader.copy()
        a = 2.0 * (BUDGET - len(f.sequence)) / (BUDGET - n)
        for i, u in enumerate(prev):
            A = a * (2 * rng.random() - 1)
            C = 2 * rng.random()
            if rng.random() < 0.5:
                ref = guide if abs(A) < 1 else prev[rng.integers(n)]
                candidate = ref - A * np.abs(C * ref - u)
            else:
                lval = 2 * rng.random() - 1
                candidate = guide + np.abs(guide - u) * exp(lval) * cos(2 * pi * lval)
            x[i], value = f.move(candidate)
            if value < score:
                leader = x[i].copy()
                score = float(value)
            if f.done():
                return


def sequence(name, loss, seed):
    q = Query(loss)
    if name in ("POA", "POA-diverse"):
        search = poa(seed=seed, diverse=name == "POA-diverse")
        code, _, _ = next(search)
        while True:
            try:
                code, _, _ = search.send(q[code])
            except StopIteration:
                break
        seq = list(q.ids)
    elif name in ("WOA", "GA"):
        oracle = legacy.Oracle(q, seed)
        (whale if name == "WOA" else genetic)(oracle)
        seq = oracle.sequence
    else:
        seq = legacy.optimize(name, q, seed)
    np.testing.assert_array_equal(seq, list(q.ids))
    assert len(seq) == len(set(seq)) == BUDGET
    return np.asarray(seq, dtype=np.int32)
