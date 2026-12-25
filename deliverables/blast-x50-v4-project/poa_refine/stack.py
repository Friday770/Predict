"""Nonnegative, regularized stacking using only predictions inside the training partition."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations

import numpy as np
import pandas as pd

from poa_typical.base import config, csv, data, transform, typical, write
from poa_typical.baselines import PAPER
from poa_typical.point import fit_point, matrix

from .base import MODELS, OUT, arrays, inner_sets, tasks
from .experimental import NAMES, design
from .learner import POINT

PATH = OUT / "stack"


def inputs(ar, query, poa, tree):
    return design(ar, query, poa, tree)[:, :5]


def solve(x, y, n):
    """Find the optimum over all faces of the 5-dimensional weight simplex."""
    residual = x - y[:, None]
    lam = float((residual**2).mean() / np.sqrt(n))
    matrix = residual.T @ residual / len(y) + lam * np.eye(x.shape[1])
    best = np.inf
    selected = None
    for size in range(1, x.shape[1] + 1):
        for support in combinations(range(x.shape[1]), size):
            active = list(support)
            w = np.linalg.solve(matrix[np.ix_(active, active)], np.ones(size))
            w /= w.sum()
            if w.min() < -1.0e-12:
                continue
            v = np.zeros(x.shape[1])
            v[active] = np.maximum(w, 0.0)
            v /= v.sum()
            loss = float(v @ matrix @ v)
            if loss < best:
                best = loss
                selected = v
    assert np.all(selected >= 0.0) and abs(selected.sum() - 1.0) < 1.0e-12
    return selected, lam


def job(key):
    t, v = tasks()[key]
    path = PATH / key
    path.mkdir(parents=True, exist_ok=True)
    if (path / "weights.json").exists():
        return key
    point = POINT / "mild" / key
    prm = config(point / "best.json")
    np.testing.assert_array_equal(prm["inner_group_ids"], t)
    cross = pd.read_csv(point / "inner.csv.gz")
    q = data()[2]
    Z = transform(q)
    col = []
    for r, k, a, b in inner_sets(key):
        ar = arrays(a)
        leaf = fit_point(matrix(Z[a], ar[1]), PAPER)
        tree = leaf.predict(matrix(Z[b])).astype(float)
        f = cross[(cross["repeat"] == r) & (cross.fold == k)]
        np.testing.assert_array_equal(f.group, b)
        np.testing.assert_allclose(f.reference, typical(b), atol=1.0e-14, rtol=0)
        col.append(inputs(ar, q[b], f.prediction.to_numpy(), tree))
    a = np.vstack(col)
    coef, penalty = solve(a, cross.reference.to_numpy(), len(t))
    df = pd.DataFrame(a, columns=NAMES)
    df[["repeat", "fold", "group", "reference"]] = cross[
        ["repeat", "fold", "group", "reference"]
    ]
    df["stack"] = a @ coef
    csv(df, path / "inner.csv.gz")
    ar = arrays(t)
    tree = fit_point(matrix(Z[t], ar[1]), PAPER)
    if key in ["fixed", "full"]:
        tree.save_model(MODELS / key / "material.ubj")
    poa = pd.read_csv(point / "pred.csv").prediction.to_numpy()
    out = np.zeros((len(q), len(NAMES)))
    for group in [t, v]:
        if len(group):
            out[group] = inputs(
                ar, q[group], poa[group], tree.predict(matrix(Z[group])).astype(float)
            )
    result = pd.DataFrame(out, columns=NAMES)
    result["group"] = np.arange(len(q))
    result["role"] = np.where(np.isin(np.arange(len(q)), t), "train", "test")
    result["stack"] = out @ coef
    result["equal"] = out.mean(1)
    csv(result, path / "pred.csv")
    meta = {
        "method": "stack",
        "task": key,
        "inner_group_ids": t,
        "weights": coef,
        "order": NAMES,
        "lambda_m2": penalty,
        "prior": PAPER,
    }
    if key in ["fixed", "full"]:
        write(MODELS / key / "stack.json", meta)
    write(path / "weights.json", meta)
    return key


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--ready", action="store_true")
    args = p.parse_args()
    keys = [
        k
        for k in tasks()
        if not args.ready or (POINT / "mild" / k / "best.json").is_file()
    ]
    print("planned", len(keys))
    with ProcessPoolExecutor(args.workers) as pool:
        for i, key in enumerate(pool.map(job, keys), 1):
            if i % 30 == 0:
                print(i, key)
    result = []
    for k in keys:
        d = config(PATH / k / "weights.json")
        result.append(
            dict(
                task=k,
                **dict(zip(NAMES, d["weights"], strict=True)),
                penalty=d["lambda_m2"],
            )
        )
    csv(pd.DataFrame(result), PATH / "all_weights.csv")


if __name__ == "__main__":
    main()
