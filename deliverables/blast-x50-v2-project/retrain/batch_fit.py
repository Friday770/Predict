"""Fit each single, two-batch and full variant. No cross-batch label modification."""

import argparse
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from retrain.base import arr, csv, read, write
from retrain.batch_data import DEST, LEVELS, TARGETS, trials
from retrain.batch_mix import COMPONENTS, predict_parts
from retrain.methods import booster, six
from retrain.metrics import aggregate


def single(job):
    x, labels, n, q = job
    res = []
    tx = six(x)
    tq = six(q)
    for y in labels.T:
        tree = booster().fit(tx, y).predict(tq).astype(float)
        res.append(predict_parts(x, y, n, q, tree))
    return np.stack(res, 1)


def indices(assign):
    for j in range(6):
        t = assign == j if j < 3 else assign != j - 3
        yield np.flatnonzero(t), np.flatnonzero(~t)


def summary(out):
    stats = []
    for name, z in out.groupby("design"):
        for response in TARGETS:
            metrics = aggregate(
                z[response].to_numpy(),
                z[[response + "_" + k for k in COMPONENTS]].values,
            )
            obs = aggregate(
                z.observed.to_numpy(),
                z[[response + "_" + k for k in COMPONENTS]].values,
            )
            for key, row, raw in zip(COMPONENTS, metrics, obs):
                stats.append(
                    {
                        "design": name,
                        "target": response,
                        "model": key,
                        "n": len(z),
                        "rmse": row[0],
                        "mae": row[1],
                        "r2": row[2],
                        "observed_rmse": raw[0],
                        "observed_mae": raw[1],
                        "observed_r2": raw[2],
                    }
                )
    return pd.DataFrame(stats)


def run(workers):
    start = time.monotonic()
    DEST.mkdir(exist_ok=True, parents=True)
    _raw, d = read()
    x, y, n, _ = arr(d)
    cases = list(trials(x, y, n))
    jobs = [
        (x[t], tr.labels[t], n[t], x[v])
        for tr in cases
        for t, v in indices(tr.assignment)
    ]
    with ProcessPoolExecutor(workers) as pool:
        results = list(pool.map(single, jobs))
    inner = np.full((len(cases), 3, len(d), len(LEVELS), len(COMPONENTS)), np.nan)
    outer = np.zeros((len(cases), len(d), len(LEVELS), len(COMPONENTS)))
    counts = np.zeros((len(cases), len(d)), int)
    records = []
    for i, tr in enumerate(cases):
        for j, (t, v) in enumerate(indices(tr.assignment)):
            assert set(t).isdisjoint(v)
            if j < 3:
                inner[i, j, v] = results[6 * i + j]
            else:
                outer[i, v] = results[6 * i + j]
                counts[i, v] += 1
        tmp = pd.DataFrame(tr.labels, columns=LEVELS)
        tmp["group"] = d.group
        tmp["batch"] = tr.assignment
        tmp["design"] = tr.kind
        tmp["repeat"] = tr.repeat
        tmp[[key + "_" + m for key in LEVELS for m in COMPONENTS]] = outer[i].reshape(
            len(d), -1
        )
        records.append(tmp)
    print(
        "coverage",
        np.unique(counts),
        "minima",
        outer.min((0, 1, 2)),
        "nonpositive",
        np.sum(outer <= 0, axis=(0, 1, 2)),
    )
    assert np.all(counts == 1) and np.isfinite(outer).all() and np.all(outer >= 0)
    np.savez_compressed(
        DEST / "folds.npz",
        inner=inner,
        outer=outer,
        labels=np.array([a.labels for a in cases]),
        assignment=np.array([a.assignment for a in cases]),
        versions=LEVELS,
        components=COMPONENTS,
    )
    obs = pd.concat(records, ignore_index=True)
    stat = summary(obs)
    csv(stat, DEST / "fixed_metrics.csv")
    print(
        stat[
            stat.model.isin(["material", "mean_e", "median_e"])
            & stat.target.isin(["bounded", "graph9", "robust3", "robust9"])
        ]
        .round(5)
        .to_string(index=False)
    )
    write(
        DEST / "fixed_run.json",
        {
            "workers": workers,
            "seconds": time.monotonic() - start,
            "tree_fits": len(jobs) * len(LEVELS),
            "batches": len(cases) * 3,
        },
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--workers", type=int, default=20)
    run(cli.parse_args().workers)
