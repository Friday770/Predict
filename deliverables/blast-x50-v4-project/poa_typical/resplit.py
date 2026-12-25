"""200 prespecified feature-stratified 78/20 masks. No winner selection across seeds."""

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from .base import DIR, OUT, SEED, csv, data, index, metrics, typical
from .baselines import one
from .point import evaluate, run, where

DEST = OUT / "resplit"
SEEDS = range(91000, 91200)


def make(seed):
    _, d, *_ = data()
    rng = np.random.default_rng(seed)
    v = []
    for _, h in d.groupby("cluster", sort=True):
        v.extend(
            rng.choice(h.group.to_numpy(), (h.split == "test").sum(), replace=False)
        )
    v = np.sort(v)
    t = np.setdiff1d(d.group, v)
    assert len(v) == 20 and len(t) == 78
    return t, v


def fit(spec):
    seed, kind, redo = spec
    return evaluate((f"ward_{seed}", kind, SEED, redo), make(seed))


def scored(seed):
    _, d, x, _y, _n = data()
    key = f"ward_{seed}" if seed != 42 else "fixed"
    t, v = make(seed)
    if seed == 42:
        np.testing.assert_array_equal(v, index()["fixed"][1])
    df = d.iloc[v][["group", "members", "cluster", "source", "y"]].copy()
    df["seed"] = seed
    df["typical"] = typical(v)
    df["same_e_count"] = np.sum(x[v, None, 6] == x[None, v, 6], axis=1)
    df["v2"] = one("ward", (t, v)).v2.to_numpy()[v]
    for k in ["poa", "mixed"]:
        f = pd.read_csv(where(key, k) / "pred.csv")
        np.testing.assert_array_equal(f.loc[f.role == "test", "group"], v)
        df[k] = f.prediction.to_numpy()[v]
    return df


def summarize(workers):
    with ProcessPoolExecutor(workers) as pool:
        f = pd.concat(pool.map(scored, [42, *SEEDS]), ignore_index=True)
    pred = DIR.parent / "retrain/results/ablation/predictions.csv.gz"
    if pred.exists():
        old = pd.read_csv(pred)
        old = old[old.suite == "resampling"]
        np.testing.assert_array_equal(old.group, f.loc[f.seed != 42, "group"])
    csv(f, DEST / "predictions.csv.gz")
    out = []
    for s, b in f.groupby("seed"):
        for target in ("typical", "y"):
            for kind in ["poa", "mixed", "v2"]:
                out.append(
                    dict(
                        seed=int(s),
                        method=kind,
                        target=target,
                        high=(b.y > 0.7).sum(),
                        small_batches=(b.same_e_count < 3).sum(),
                        **metrics(b[target], b[kind]),
                    )
                )
    tab = pd.DataFrame(out)
    csv(tab, DEST / "scores.csv")
    stats = []
    for (k, t), a in tab.groupby(["method", "target"]):
        for metric in ["rmse", "mae", "r2"]:
            h = a[a.seed != 42]
            assert len(h) == 200
            p = h[metric]
            ref = a.loc[a.seed == 42, metric].iloc[0]
            count = (p >= ref).sum() if metric == "r2" else (p <= ref).sum()
            stats.append(
                {
                    "method": k,
                    "target": t,
                    "metric": metric,
                    "fixed": ref,
                    "mean": p.mean(),
                    "median": p.median(),
                    "p10": p.quantile(0.1),
                    "p90": p.quantile(0.9),
                    "at_least_as_good": count,
                    "minimum": p.min(),
                    "maximum": p.max(),
                }
            )
    stats = pd.DataFrame(stats)
    csv(stats, DEST / "summary.csv")
    print(stats.round(6).to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=32)
    p.add_argument("--redo", action="store_true")
    opt = p.parse_args()
    DEST.mkdir(exist_ok=True, parents=True)
    np.testing.assert_array_equal(make(42)[1], index()["fixed"][1])
    run([(s, k, opt.redo) for s in SEEDS for k in ["poa", "mixed"]], fit, opt.workers)
    summarize(min(12, opt.workers))
