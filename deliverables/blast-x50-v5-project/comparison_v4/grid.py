"""Exact 8,192-profile inner losses for the two frozen models, no outer labels."""

import argparse
from functools import lru_cache
from time import monotonic

import numpy as np
import pandas as pd

from poa_refine.base import arrays
from poa_refine.learner import design
from poa_typical.base import config, data, inner, transform, typical
from poa_typical.pelican import SPACE, params
from poa_typical.point import fit_point, matrix, run

from .common import OUT, PRIOR, V3, check_input, point_path, tasks

GRID = OUT / "grid"
MODELS = ("poa", "batch")
SIZES = SPACE["n_estimators"]
CHUNK = 64
TOTAL = int(np.prod([len(x) for x in SPACE.values()]))


def store(key, kind, i):
    return GRID / f"{key}_{kind}_{i:04d}.npy"


@lru_cache(maxsize=3)
def build(key, kind):
    train, _ = tasks()[key]
    z = transform(data()[2])
    result = []
    for r, _fold, a, b in inner(train):
        if kind == "batch":
            rule = design(kind, arrays(a), data()[2][b])
            y = rule.label
        else:
            rule = None
            y = typical(a)
        result.append((r, matrix(z[a], y), matrix(z[b]), typical(b), rule))
    return result


def segment(job):
    key, kind, start = job
    dest = store(*job)
    if dest.exists():
        return key, kind, start, "cached"
    go = monotonic()
    tasks_in = build(key, kind)
    size = len(tasks()[key][0])
    rows = np.empty((CHUNK, 4, 3))
    for j in range(CHUNK):
        conf = params(SPACE, 4 * (start + j))
        conf["n_estimators"] = SIZES[-1]
        sq = np.zeros((4, 3))
        for r, x, b, v, rule in tasks_in:
            fit = fit_point(x, conf)
            for i, n in enumerate(SIZES):
                p = fit.predict(b, iteration_range=(0, n)).astype(float)
                if rule is not None:
                    p = rule.restore(p)
                sq[i, r] += np.square(p - v).sum()
        rows[j] = np.sqrt(sq / size)
    tmp = dest.with_suffix(".part.npy")
    np.save(tmp, rows.reshape(-1, 3))
    tmp.replace(dest)
    return key, kind, start, round(monotonic() - go, 1)


def saved(key, kind):
    return key == "fixed" and kind == "poa"


def surface(key, kind):
    if saved(key, kind):
        scores = pd.read_csv(V3 / "stability/fixed_poa.csv.gz")
        np.testing.assert_array_equal(scores.code, np.arange(TOTAL))
        mat = scores[["r1", "r2", "r3"]].to_numpy()
    else:
        mat = np.concatenate(
            [np.load(store(key, kind, i)) for i in range(0, TOTAL // 4, CHUNK)]
        )
    assert mat.shape == (8192, 3) and np.isfinite(mat).all()
    path = point_path(key, kind)
    ref = pd.read_csv(path / "trace.csv")
    assert len(ref) == ref.code.nunique() == 240
    np.testing.assert_allclose(
        ref[["r1", "r2", "r3"]], mat[ref.code], atol=1e-12, rtol=0
    )
    np.testing.assert_allclose(
        ref.objective, mat[ref.code].mean(axis=1), atol=1e-12, rtol=0
    )
    spec = config(path / "best.json")
    np.testing.assert_array_equal(spec["inner_group_ids"], tasks()[key][0])
    assert int(ref.code.iat[ref.objective.argmin()]) == int(spec["code"])
    return mat


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    check_input()
    GRID.mkdir(exist_ok=True)
    pairs = [(k, m) for k in PRIOR for m in MODELS]
    jobs = [
        (k, m, i)
        for k, m in pairs
        if not saved(k, m)
        for i in range(0, TOTAL // 4, CHUNK)
        if not store(k, m, i).is_file()
    ]
    if not args.verify_only and jobs:
        run(jobs, segment, args.workers)
    for k, m in pairs:
        table = surface(k, m)
        print("verified", k, m, table.shape, float(table.mean(1).min()), flush=True)
    print("Exact inner surfaces verified", len(pairs), len(pairs) * TOTAL)


if __name__ == "__main__":
    main()
