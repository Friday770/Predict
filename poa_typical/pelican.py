"""Discrete POA, equations (7)-(9). Generator lets multiple folds run on a GPU."""

from math import prod

import numpy as np

from .base import SEED

SPACE = {
    "max_depth": [1, 2],
    "learning_rate": [0.01, 0.02, 0.03, 0.05],
    "min_child_weight": [1, 3, 5, 10],
    "reg_lambda": [5, 10, 20, 30],
    "reg_alpha": [0.0, 0.003, 0.01, 0.03],
    "gamma": [0.0, 0.0001, 0.001, 0.003],
    "n_estimators": [200, 350, 500, 700],
}
INITIAL = np.array(
    [
        [0, 0, 0, 0, 0, 0, 2],
        [1, 0, 1, 1, 0, 1, 3],
        [0, 2, 1, 0, 1, 0, 1],
        [1, 2, 2, 2, 1, 1, 2],
        [0, 3, 3, 3, 2, 2, 0],
        [1, 1, 0, 2, 0, 0, 3],
    ]
)
BUDGET = 240


def params(space, code):
    ix = np.unravel_index(code, tuple(map(len, space.values())))
    return {k: v[j] for (k, v), j in zip(space.items(), ix, strict=True)}


def poa(space=SPACE, seed=SEED, initial=INITIAL, diverse=False):
    """Yield (integer configuration, phase, proposal count), receive its inner RMSE."""
    shape = np.array(list(map(len, space.values())))
    n = 12
    dim = len(shape)
    rng = np.random.default_rng(seed)
    total = prod(map(int, shape))
    assert total >= BUDGET
    cache = {}
    stuck = calls = 0

    def draw():
        while True:
            i = int(rng.integers(total))
            if i not in cache:
                return i

    def decode(i):
        return (np.array(np.unravel_index(i, shape)) + 0.5) / shape

    def encode(u):
        return int(
            np.ravel_multi_index(np.clip((u * shape).astype(int), 0, shape - 1), shape)
        )

    assert initial.shape == (6, dim)
    start = [int(np.ravel_multi_index(row, shape)) for row in initial]
    assert len(set(start)) == 6
    for i in range(n):
        code = start[i] if i < 6 else draw()
        calls += 1
        cache[code] = yield code, "warm" if i < 6 else "random", calls
    x = np.stack([decode(i) for i in cache])
    scores = np.array(list(cache.values()), float)
    if diverse:
        from scipy.stats import qmc

        extra = iter(qmc.Sobol(dim, seed=int(rng.integers(10**8))).random_base2(9))
    while len(cache) < BUDGET:
        pid = int(rng.integers(n))
        prey = x[pid].copy()
        v = scores[pid]
        for phase in ("global", "local"):
            for i in range(n):
                u = x[i]
                if phase == "global":
                    delta = prey - rng.integers(1, 3) * u if v < scores[i] else u - prey
                    z = u + rng.random() * delta
                else:
                    fraction = (len(cache) - n) / (BUDGET - n)
                    z = u + 0.2 * (1 - fraction) * (2 * rng.random(dim) - 1) * u
                z = z.clip(0, 1)
                code = encode(z)
                calls += 1
                what = phase
                if diverse and code in cache:
                    for _ in range(6):
                        z = x[rng.choice(scores.argsort()[:3])].copy()
                        j = rng.integers(dim)
                        z[j] = (rng.integers(shape[j]) + 0.5) / shape[j]
                        if encode(z) not in cache:
                            break
                    else:
                        z = next(extra, rng.random(dim))
                    code = encode(z)
                    what = "diverse"
                if stuck >= 200:
                    code = draw()
                    z = decode(code)
                    what = "rescue"
                if code not in cache:
                    cache[code] = yield code, what, calls
                    stuck = 0
                else:
                    stuck += 1
                if cache[code] < scores[i]:
                    x[i] = z
                    scores[i] = cache[code]
                if len(cache) == BUDGET:
                    return


def search(evaluate, space=SPACE, seed=SEED, initial=INITIAL, diverse=False):
    gen = poa(space, seed, initial, diverse)
    code, phase, calls = next(gen)
    rows = []
    while True:
        val = evaluate(params(space, code))
        row = record(code, phase, calls, val, space)
        rows.append(row)
        try:
            code, phase, calls = gen.send(row["objective"])
        except StopIteration:
            break
    assert len(rows) == len({r["code"] for r in rows}) == BUDGET
    return rows


def record(code, phase, calls, loss, space=SPACE):
    assert len(loss) == 3 and np.isfinite(loss).all()
    return dict(
        code=code,
        phase=phase,
        calls=calls,
        objective=float(np.mean(loss)),
        r1=float(loss[0]),
        r2=float(loss[1]),
        r3=float(loss[2]),
        **params(space, code),
    )
