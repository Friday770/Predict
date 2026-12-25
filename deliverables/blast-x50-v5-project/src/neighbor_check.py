"""Distinguish choosing a few calibration cases from discarding known records."""

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from common import arrays, load
from extra_folds import OUT, save_results
from material_cache import DEST as PREV
from material_cache import plans
from recipe import PRIOR, verify_inputs
from src.material import predict
from weighted import CENTER, distances, training

DEST = OUT / "neighbors"


def run(item):
    suite, r, t, v, part, par = item
    assert part.suite.eq(suite).all() and part["repeat"].eq(r).all()
    d = load(False)
    x, y = arrays(d)
    n = d.n.to_numpy()
    z = part[
        [
            "group",
            "members",
            "source",
            "n",
            "x50_m",
            "suite",
            "repeat",
            "split_id",
            "material",
        ]
    ].copy()
    np.testing.assert_array_equal(v, z.group)
    assert set(t).isdisjoint(v)
    g = part.xgb.to_numpy()
    q = CENTER
    w = distances(x[t], x[v]) @ np.r_[q[:4] ** -2, q[4] ** 2, 1.0]
    for k in [3, 5, 7]:
        p = []
        for j, s in enumerate(v):
            same = x[t, 6] == x[s, 6]
            close = np.flatnonzero(same)
            choose = close[np.argsort(w[j, close], kind="stable")[:k]]
            same[choose] = False
            h = t[~same]
            a = predict(
                training(x[h], y[h], n[h], q, PRIOR),
                x[[s]],
                g[j : j + 1],
                par["rho"],
                par["lambda"],
            )
            p.append(a[0])
            if len(close) <= k:
                np.testing.assert_allclose(
                    a, part.material.iloc[j], atol=1.0e-10, rtol=0
                )
        z[f"near{k}"] = p
    z["combined"] = z[["near3", "near5", "near7"]].mean(axis=1)
    z["mix5"] = (z.near5 + z.material) / 2
    return z


if __name__ == "__main__":
    arg = argparse.ArgumentParser()
    arg.add_argument("--workers", type=int, default=12)
    opts = arg.parse_args()
    verify_inputs()
    parts = {
        i: z.sort_values("group")
        for i, z in pd.read_csv(PREV / "predictions.csv").groupby("split_id")
    }
    p = (
        pd.read_csv(PREV / "selected.csv")
        .query("model=='material'")
        .set_index("split_id")
    )
    jobs = [
        (k, r, t, v, parts[i], p.loc[i])
        for i, (k, r, _, t, v) in enumerate(plans(load(False)))
        if len(v)
    ]
    with ProcessPoolExecutor(opts.workers) as pool:
        tab = pd.concat(pool.map(run, jobs))
    save_results(DEST, tab, ["material", "near3", "near5", "near7", "combined", "mix5"])
