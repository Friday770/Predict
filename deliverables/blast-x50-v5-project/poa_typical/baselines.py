"""Transparent comparisons, Table 1, validation of prior constraints and input clustering."""

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.cluster.hierarchy import fcluster, linkage
from sklearn.metrics import silhouette_score

from retrain.batch_mix import coefs, predict_parts

from .base import (
    DIR,
    FIELDS,
    MODELS,
    OUT,
    VARS,
    config,
    csv,
    data,
    index,
    transform,
    typical,
)
from .point import PARAMS, fit_point, matrix, where

PAPER = {
    "max_depth": 2,
    "learning_rate": 0.05,
    "min_child_weight": 1,
    "reg_lambda": 5,
    "reg_alpha": 0.0,
    "gamma": 0.0,
    "n_estimators": 500,
}
COEFS = coefs(np.array([0.70, 0.50, 0.0, 0.0, 0.20, 0.20, 0.0]))
CONTROL = [
    "v2",
    "mean_e",
    "typical_e",
    "default",
    "default_prior",
    "paper",
    "paper_raw",
]
FROZEN = ["free_locked", "seven_locked", "nobd_locked", "means_locked", "mix_locked"]


def one(key, partition=None):
    _raw, d, x, y, n = data()
    t, _v = index()[key] if partition is None else partition
    z = transform(x)
    a = typical(t)

    def apply(label, p=PAPER, kind="poa"):
        f = transform(x, kind)
        return fit_point(matrix(f[t], label), p, kind).predict(matrix(f)).astype(float)

    p = apply(a)
    p0 = apply(y[t])
    parts = [
        predict_parts(x[t], target, n[t], x, tree)
        for target, tree in [(y[t], p0), (a, p)]
    ]
    old = np.column_stack(parts) @ COEFS
    same = x[:, 6, None] == x[t, 6]
    base = np.divide(
        same @ y[t],
        same.sum(1),
        out=np.full(len(x), y[t].mean()),
        where=same.sum(1) > 0,
    )
    base_t = np.divide(
        same @ a, same.sum(1), out=np.full(len(x), a.mean()), where=same.sum(1) > 0
    )
    mod = xgb.train(PARAMS, matrix(z[t], a), num_boost_round=100)
    df = pd.DataFrame(
        {
            "task": key,
            "group": d.group,
            "role": np.where(np.isin(d.group, t), "train", "test"),
            "v2": old,
            "mean_e": base,
            "typical_e": base_t,
            "default": mod.predict(matrix(z)),
            "default_prior": apply(a, {"n_estimators": 100}),
            "paper": p,
            "paper_raw": p0,
        }
    )
    if key in ("fixed", "full") or (
        key.startswith("cv_") and int(key.split("_")[1]) < 3
    ):
        cfg = config(where(key, "poa") / "best.json")["params"]
        for name in ["free", "seven", "nobd"]:
            df[name + "_locked"] = apply(a, cfg, name)
        df["means_locked"] = apply(y[t], cfg)
        df["mix_locked"] = apply(0.7 * a + 0.3 * y[t], cfg)
    return df


def controls(workers):
    with ProcessPoolExecutor(workers) as pool:
        tab = pd.concat(pool.map(one, index()), ignore_index=True)
    csv(tab, OUT / "controls.csv.gz")
    previous = DIR.parent / "retrain/results/consensus/swarm_predictions.csv.gz"
    if previous.exists():
        old = pd.read_csv(previous)
        modes = {
            "near": "near",
            "five": "cv",
            "random": "balanced",
            "prefix": "source",
            "unseen_e": "elastic",
            "replay": "fixed",
        }
        old = old[old.suite.isin(modes)].copy()

        def tag(z):
            mode = modes[z.suite]
            if mode == "fixed":
                return mode
            if mode in ("source", "elastic"):
                return f"{mode}_{z.fold:02}"
            return f"{mode}_{z['repeat']:02}_{z.fold}"

        old["task"] = old.apply(tag, axis=1)
        c = old.merge(
            tab[tab.role == "test"], on=["task", "group"], validate="one_to_one"
        )
        assert len(c) == len(old) == len(tab[tab.role == "test"])
        np.testing.assert_allclose(c.fixed, c.v2, rtol=0, atol=2.0e-12)
        refs = pd.read_csv(OUT / "outer_targets.csv.gz").query("role=='test'")
        b = c.merge(refs, on=["task", "group"], validate="one_to_one")
        np.testing.assert_allclose(b.consensus, b.typical, rtol=0, atol=2.0e-12)
        print(
            "Prior V2 match:",
            len(b),
            "independent predictions and same-fold references",
        )


def description():
    _, d, x, y, _n = data()
    z = transform(x)
    w = (z - z.mean(0)) / z.std(0)
    tree = linkage(w, method="ward")
    results = []
    for k in range(2, 11):
        labs = fcluster(tree, t=k, criterion="maxclust")
        count = np.bincount(labs)[1:]
        results.append(
            {
                "k": k,
                "silhouette": silhouette_score(w, labs),
                "small": count.min(),
                "large": count.max(),
            }
        )
    csv(pd.DataFrame(results), OUT / "ward.csv")
    csv(pd.crosstab(d.cluster, d.split).reset_index(), OUT / "clusters.csv")
    stats = []
    for view, f, keys in [("original", x, FIELDS), ("paper", z, VARS)]:
        corr = np.corrcoef(f.T)
        vif = np.diag(np.linalg.inv(corr))
        for j, key in enumerate(keys):
            col = f[:, j]
            stats.append(
                {
                    "form": view,
                    "field": key,
                    "min": col.min(),
                    "max": col.max(),
                    "mean": col.mean(),
                    "std": col.std(ddof=1),
                    "median": np.median(col),
                    "vif": vif[j],
                    "corr_mean": np.corrcoef(col, y)[0, 1],
                }
            )
    csv(pd.DataFrame(stats), OUT / "variables.csv")
    ranges = []
    for name, ids in [
        ("fixed_train", index()["fixed"][0]),
        ("fixed_test", index()["fixed"][1]),
        ("full", index()["full"][0]),
    ]:
        for k, a in [
            ("means", y[ids]),
            ("typical", typical(ids)),
            ("mixed", 0.7 * typical(ids) + 0.3 * y[ids]),
        ]:
            diff = abs(a - y[ids])
            e = x[ids, 6]
            num = np.unique(e)
            r = sum(np.square(a[e == b] - a[e == b].mean()).sum() for b in num)
            ranges.append(
                {
                    "scope": name,
                    "label": k,
                    "N": len(a),
                    "minimum": a.min(),
                    "maximum": a.max(),
                    "mean": a.mean(),
                    "median": np.median(a),
                    "sd": a.std(ddof=1),
                    "within_E_sd": np.sqrt(r / (len(a) - len(num))),
                    "mean_shift": diff.mean(),
                    "max_shift": diff.max(),
                    "moved_10cm": (diff > 0.10).sum(),
                    "above_70cm": (a > 0.7).sum(),
                }
            )
    csv(pd.DataFrame(ranges), OUT / "dispersion.csv")


def ice(stage="fixed"):
    prefix = "full_" if stage == "full" else ""
    _, _d, x, _y, _n = data()
    t, _v = index()[stage]
    z = transform(x)
    out = []
    paths = {}
    gain = []
    cfg = config(where(stage, "poa") / "best.json")["params"]
    for kind in ["poa", "mixed", "free", "free_locked", "events"]:
        if kind == "free_locked":
            model = fit_point(matrix(z[t], typical(t)), cfg, "free")
        else:
            model = xgb.Booster(params={"nthread": 1, "device": "cpu"})
            model.load_model(MODELS / stage / (kind + ".ubj"))
            model.set_param({"nthread": 1})
        g = model.get_score(importance_type="total_gain")
        for j, name in enumerate(VARS):
            gain.append(
                {
                    "method": kind,
                    "field": name,
                    "gain": g.get(f"f{j}", 0) / sum(g.values()),
                }
            )
        for j, name, s in [(3, "pf", -1), (4, "x_b", 1)]:
            grid = np.unique(
                np.r_[z[:, j], np.linspace(z[:, j].min(), z[:, j].max(), 201)]
            )
            frame = np.repeat(z, len(grid), axis=0)
            frame[:, j] = np.tile(grid, len(z))
            a = model.predict(matrix(frame)).reshape(len(x), len(grid)).astype(float)
            paths[name] = grid
            paths[kind + "_" + name] = a
            rev = (np.maximum.accumulate(a * s, axis=1) - s * a).max(1)
            if kind not in ("free", "free_locked"):
                assert (rev <= 1.0e-7).all()
            out.append(
                {
                    "method": kind,
                    "input": name,
                    "N": len(z),
                    "points": len(grid),
                    "reversed": int((rev > 1.0e-7).sum()),
                    "over5mm": int((rev > 0.005).sum()),
                    "max_reversal": rev.max(),
                    "flat": int((np.ptp(a, axis=1) < 1.0e-7).sum()),
                    "median_range": np.median(np.ptp(a, axis=1)),
                }
            )
    np.savez_compressed(OUT / (prefix + "ice.npz"), **paths)
    csv(pd.DataFrame(out), OUT / (prefix + "ice_summary.csv"))
    csv(pd.DataFrame(gain), OUT / (prefix + "gain.csv"))
    print(pd.DataFrame(out).round(6).to_string(index=False))


if __name__ == "__main__":
    pa = argparse.ArgumentParser()
    pa.add_argument("--workers", type=int, default=8)
    opt = pa.parse_args()
    description()
    ice()
    ice("full")
    controls(opt.workers)
