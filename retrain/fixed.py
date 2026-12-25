"""Fixed algorithm x label-policy factorial experiment on split-exclusive data."""

import argparse
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import xgboost
from sklearn.ensemble import ExtraTreesRegressor

from retrain.base import RESULTS, arr, csv, plans, read, write
from retrain.clean import MAIN_POLICIES, variants
from retrain.methods import METHODS, fit_predict
from retrain.metrics import references, summary

TARGET = RESULTS / "fixed"


def single(job):
    x, y, n, med, v = job
    vs, rel = variants(x, y, n, med)
    out = []
    seen = {}
    for k in MAIN_POLICIES:
        w = rel if k == "weighted" else np.ones(len(y))
        key = vs[k].tobytes(), w.tobytes()
        if key not in seen:
            seen[key] = fit_predict(x, vs[k], n, w, v)
        out.append(seen[key])
    return np.stack(out, 1)


def run(workers):
    assert xgboost.__version__ and ExtraTreesRegressor
    TARGET.mkdir(exist_ok=True, parents=True)
    raw, d = read()
    splits = plans(d)[:-1]
    x, y, n, med = arr(d)
    start = time.monotonic()
    # Pass only the training labels to each worker.
    jobs = [(x[t], y[t], n[t], med[t], x[v]) for *_, t, v in splits]
    predictions = []
    with ProcessPoolExecutor(workers) as pool:
        for i, out in enumerate(pool.map(single, jobs)):
            predictions.append(out)
            if (i + 1) % 25 == 0:
                print(
                    i + 1, "/", len(jobs), "elapsed", round(time.monotonic() - start, 1)
                )
    p = np.concatenate(predictions)
    np.savez_compressed(
        TARGET / "predictions.npz",
        pred=p,
        methods=METHODS,
        train_versions=MAIN_POLICIES,
    )
    ref = references(d, splits)
    csv(ref, RESULTS / "test_references.csv.gz")
    desc = pd.DataFrame(
        [{"train_version": a, "model": b} for a in MAIN_POLICIES for b in METHODS]
    )
    tab = summary(raw, ref, p.reshape(len(p), -1), desc)
    csv(tab, TARGET / "metrics.csv")
    write(
        TARGET / "run.json",
        {
            "workers": workers,
            "seconds": time.monotonic() - start,
            "tasks": len(jobs),
            "predictions": int(p.size),
        },
    )
    for target in ["observed", "bounded", "graph3", "graph9"]:
        print(target)
        sub = tab[(tab.suite == "five") & (tab.reference == target)]
        print(
            sub.nsmallest(4, "rmse")[["train_version", "model", "rmse", "mae", "r2"]]
            .round(6)
            .to_string(index=False)
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=16)
    run(ap.parse_args().workers)
