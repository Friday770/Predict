"""Reuse training-exclusive cross-predictions across search algorithms."""

import argparse
import hashlib
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from sklearn.model_selection import KFold

from retrain.base import HERE, RESULTS, arr, balanced, plans, read, write
from retrain.clean import VERSIONS, variants
from retrain.components import COLUMNS, design, material
from retrain.methods import booster, six
from src.material import predict
from src.weighted import CENTER, training

TARGET = RESULTS / "crossfit"
REPS = 3
CANDIDATES = [
    "observed",
    "residual",
    "matched",
    "graph1",
    "bounded",
    "graph3",
    "graph9",
]
SEED = 323101


def stamp():
    h = hashlib.sha256()
    for key in ["crossfit", "base", "methods", "clean", "components"]:
        h.update((HERE / (key + ".py")).read_bytes())
    return h.hexdigest()


def inner_plan(e, kind):
    for r in range(REPS):
        if kind in ["two_e", "three_e"]:
            folds = 3 if kind == "three_e" else 2
            parts = balanced(e, folds, SEED + r)
        else:
            parts = KFold(5, shuffle=True, random_state=SEED + r).split(e)
        for t, v in parts:
            yield r, t, v


def vector(x, y, n, med, q, check=False):
    labels, _ = variants(x, y, n, med)
    tx = six(x)
    tv = six(q)
    ans = []
    for key in CANDIDATES:
        response = labels[key]
        m = booster().fit(tx, response)
        g = np.column_stack(
            [m.predict(tv, iteration_range=(0, end)) for end in [100, 250, 500]]
        ).astype(float)
        out = design(x, response, n, q, g)
        if check:
            a = training(x, response, n, CENTER, (-0.1, 0.2))
            np.testing.assert_allclose(
                material(out), predict(a, q, g[:, 2], 0.65, 0), atol=2.0e-11, rtol=0
            )
        ans.append(out)
    return np.stack(ans, 1)


def build(job):
    i, kind, t, v, x, y, n, med, q, signature = job
    path = TARGET / f"{i:03}.npz"
    if path.exists():
        with np.load(path) as f:
            if (
                f["stamp"] == signature
                and np.array_equal(t, f["t"])
                and np.array_equal(v, f["v"])
            ):
                return i
    inner = np.zeros((REPS, len(t), len(CANDIDATES), len(COLUMNS)))
    refs = np.zeros((REPS, len(t), len(VERSIONS)))
    check = np.zeros((REPS, len(t)), int)
    for r, a, b in inner_plan(x[:, 6], kind):
        assert not set(t[a]) & set(t[b]) and not set(t) & set(v)
        assert len(a) + len(b) == len(t)
        inner[r, b] = vector(x[a], y[a], n[a], med[a], x[b])
        # Inner reference is constructed only after the inner model has predicted.
        versions, _ = variants(x[b], y[b], n[b], med[b])
        refs[r, b] = np.stack([versions[k] for k in VERSIONS], 1)
        check[r, b] += 1
    assert (check == 1).all() and np.isfinite(inner).all()
    outer = (
        vector(x, y, n, med, q, True)
        if len(q)
        else np.zeros((0, len(CANDIDATES), len(COLUMNS)))
    )
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp, inner=inner, outer=outer, targets=refs, t=t, v=v, stamp=signature
    )
    tmp.replace(path)
    return i


def main(workers):
    _raw, d = read()
    x, y, n, med = arr(d)
    cases = plans(d)
    TARGET.mkdir(exist_ok=True, parents=True)
    signature = stamp()
    jobs = [
        (i, k, t, v, x[t], y[t], n[t], med[t], x[v], signature)
        for i, (k, _, _, t, v) in enumerate(cases)
    ]
    start = time.monotonic()
    with ProcessPoolExecutor(workers) as pool:
        for j, idx in enumerate(pool.map(build, jobs)):
            assert idx == j
            if (j + 1) % 20 == 0:
                print(
                    j + 1,
                    "of",
                    len(jobs),
                    "elapsed",
                    round(time.monotonic() - start, 2),
                )
    write(
        TARGET / "run.json",
        {
            "workers": workers,
            "seconds": time.monotonic() - start,
            "tasks": len(jobs),
            "reps": REPS,
            "cv_seed": SEED,
            "policies": CANDIDATES,
            "refs": VERSIONS,
            "columns": COLUMNS,
            "code": signature,
            "tree_fits": sum(
                (sum(1 for _ in inner_plan(x[t, 6], k)) + int(bool(len(v))))
                * len(CANDIDATES)
                for k, _, _, t, v in cases
            ),
        },
    )
    print("complete", round(time.monotonic() - start, 2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=20)
    main(ap.parse_args().workers)
