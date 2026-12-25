"""Trend-aware controls and fixed denoising variants."""

import argparse
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from retrain.base import DATA, FIELDS, RESULTS, arr, csv, plans, read, write
from retrain.metrics import aggregate, references
from retrain.resample import fit
from retrain.strata import CLEANERS, adjust, candidates, names

DEST = RESULTS / "strata"


def make(x, y, n, q):
    labels = adjust(x, y, n)
    response = []
    for name in CLEANERS:
        tree, mat = fit(x, labels[name], n, q)
        a = candidates(x, labels[name], n, q, mat)
        response.append(np.column_stack([tree, mat, a]))
    return np.stack(response, axis=1)


def input_wrapper(params):
    return make(*params)


def run(workers):
    start = time.monotonic()
    DEST.mkdir(exist_ok=True, parents=True)
    raw, d = read()
    x, y, n, _med = arr(d)
    splits = plans(d)[:-1]
    jobs = [(x[t], y[t], n[t], x[v]) for *_, t, v in splits]
    with ProcessPoolExecutor(workers) as pool:
        p = np.concatenate(list(pool.map(input_wrapper, jobs)), axis=0)
    models = ["xgb", "material"] + names()
    ref = references(d, splits)
    labels = adjust(x, y, n)
    info = []
    for name in labels:
        z = d[["group", "members", *FIELDS, "n"]].copy()
        z["target_version"] = name
        z["x50_observed_mean_m"] = y
        z["x50_adjusted_m"] = labels[name]
        z["delta_m"] = labels[name] - y
        z["weight"] = 1.0
        if name != "observed":
            csv(z, DATA / f"blast_{name}.csv")
        err = z.x50_adjusted_m - z.groupby("e_gpa").x50_adjusted_m.transform("mean")
        info.append(
            {
                "version": name,
                "mean_adjust_m": abs(z.delta_m).mean(),
                "maximum_m": abs(z.delta_m).max(),
                "modified": (abs(z.delta_m) > 1e-10).sum(),
                "within_e_sd_m": np.sqrt((err**2).sum() / (len(y) - d.e_gpa.nunique())),
            }
        )
    csv(pd.DataFrame(info), DEST / "dispersion.csv")
    np.savez_compressed(
        DEST / "predictions.npz", pred=p, methods=models, train_versions=CLEANERS
    )
    desc = pd.DataFrame(
        [
            {"train_version": name, "model": model}
            for name in CLEANERS
            for model in models
        ]
    )
    f = []
    for suite, z in ref.groupby("suite"):
        pred = p[z.index].reshape(len(z), -1)
        for key in ["observed", "event"]:
            xx = (
                z[["group"]]
                .assign(pos=np.arange(len(z)))
                .merge(raw[["group", "x50_m"]], on="group")
            )
            truth, est = (
                (z.observed.to_numpy(), pred)
                if key == "observed"
                else (xx.x50_m.to_numpy(), pred[xx.pos])
            )
            tmp = desc.copy()
            tmp["suite"] = suite
            tmp["reference"] = key
            tmp["n"] = len(est)
            tmp[["rmse", "mae", "r2", "bias_m", "within_5cm"]] = aggregate(truth, est)
            f.append(tmp)
    stat = pd.concat(f, ignore_index=True)
    csv(stat, DEST / "metrics.csv")
    write(
        DEST / "run.json",
        {
            "seconds": time.monotonic() - start,
            "workers": workers,
            "policies": CLEANERS,
            "methods": models,
            "eval": int(p.size),
        },
    )
    focus = stat[(stat.reference == "observed") & (stat.suite == "five")]
    print(pd.DataFrame(info).round(5).to_string(index=False))
    print(focus.nsmallest(10, "rmse").round(6).to_string(index=False))
    print(
        focus[
            focus.model.isin(
                ["material", "xgb", "boost_log_volume_a1", "same_log_height_a1"]
            )
        ]
        .round(6)
        .to_string(index=False)
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--workers", type=int, default=20)
    run(cli.parse_args().workers)
