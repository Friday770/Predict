"""Supplemental site proxy stress tests. These are not production models."""

from itertools import product

import numpy as np
import pandas as pd
from scipy.optimize import lsq_linear

from poa_typical.base import csv, data, metrics, transform, typical

from .base import OUT, arrays, select, tasks
from .batch import forward
from .learner import POINT


def candidate(x, y, q, dims, reg):
    _, labels, counts = np.unique(x[:, 6], return_inverse=True, return_counts=True)
    wt = 1.0 / counts[labels] / len(counts)
    if dims == 0:
        return np.full(len(q), wt @ y)
    cols = [3, 4] if dims == 2 else [3, 4, 0, 1, 2, 5]
    z = np.log(transform(x)[:, cols])
    u = np.log(transform(q)[:, cols])
    scale = (wt @ ((z - wt @ z) ** 2)) ** 0.5
    scale = scale.clip(min=0.1)
    ref = np.r_[-0.10, 0.20, np.zeros(dims - 2)] * scale
    lower = np.full(dims, -np.inf)
    lower[1] = 0
    upper = np.full(dims, np.inf)
    upper[0] = 0
    design = np.vstack(
        [np.sqrt(wt[:, None]) * (z - wt @ z) / scale, reg**0.5 * np.eye(dims)]
    )
    value = np.r_[np.sqrt(wt) * (np.log(y) - wt @ np.log(y)), ref * reg**0.5]
    b = lsq_linear(design, value, bounds=(lower, upper), method="bvls").x / scale
    factor = wt @ y / (wt @ np.exp(z @ b))
    return np.exp(u @ b) * factor


SPACE = [(0, 0.0)] + list(product([2, 6], [0.01, 0.1, 1.0, 10.0]))


def predict(t, v):
    x, _y, _n, _a, h = arrays(t)
    q = data()[2][v]
    pred = np.column_stack([candidate(x, h, q, d, r) for d, r in SPACE])
    graph = q.copy()
    graph[:, 4:6] = 1.0
    return forward(graph, pred)


def run():
    _raw, d, x, _y, _n = data()
    preds = []
    tuning = []
    for key in select(["source", "elastic"]):
        t, v = tasks()[key]
        errors = []
        for e in np.unique(x[t, 6]):
            j = x[t, 6] == e
            estimate = predict(t[~j], t[j])
            errors.append(((estimate - typical(t[j])[:, None]) ** 2).mean(0))
        rmse = np.mean(errors, axis=0) ** 0.5
        best = rmse.argmin()
        for h, ((dims, pen), score) in enumerate(zip(SPACE, rmse, strict=True)):
            tuning.append(
                {
                    "task": key,
                    "candidate": h,
                    "dims": dims,
                    "reg": pen,
                    "rmse": score,
                    "winner": h == best,
                }
            )
        prediction = predict(t, v)
        rows = d.iloc[v][["group", "members", "source", "e_gpa", "y"]].copy()
        rows["task"] = key
        rows["suite"] = key.split("_")[0]
        rows["typical"] = typical(v)
        rows["mean"] = prediction[:, 0]
        rows["prior2"] = prediction[:, SPACE.index((2, 1.0))]
        rows["prior6"] = prediction[:, SPACE.index((6, 1.0))]
        rows["nested"] = prediction[:, best]
        rows["batch"] = pd.read_csv(
            POINT / "batch" / key / "pred.csv"
        ).prediction.to_numpy()[v]
        preds.append(rows)
    preds = pd.concat(preds, ignore_index=True)
    results = []
    for suite, f in preds.groupby("suite"):
        for m in ["batch", "mean", "prior2", "prior6", "nested"]:
            for ref in ["typical", "y"]:
                results.append(
                    dict(suite=suite, method=m, target=ref, **metrics(f[ref], f[m]))
                )
    dest = OUT / "transfer"
    csv(preds, dest / "predictions.csv")
    csv(pd.DataFrame(tuning), dest / "search.csv")
    tab = pd.DataFrame(results)
    csv(tab, dest / "scores.csv")
    print(
        tab[tab.target == "typical"][["suite", "method", "rmse", "mae", "r2"]]
        .round(5)
        .to_string(index=False)
    )


if __name__ == "__main__":
    run()
