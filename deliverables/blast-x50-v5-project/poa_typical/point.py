"""Run the actual two-phase pelican search separately for each outer training fold."""

import argparse
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from time import monotonic

import numpy as np
import pandas as pd
import xgboost as xgb

from .base import (
    MODELS,
    OUT,
    SEED,
    csv,
    data,
    digest,
    group,
    index,
    inner,
    metrics,
    parts,
    transform,
    write,
    ytrain,
    yval,
)
from .pelican import BUDGET, INITIAL, SPACE, search

ROOT = OUT / "point"
PARAMS = {
    "objective": "reg:squarederror",
    "nthread": 1,
    "device": "cpu",
    "tree_method": "hist",
    "seed": 2026,
}
TESTED = ("poa", "events", "means", "mixed", "free", "seven", "nobd", "diverse")


def where(task, kind):
    return ROOT / kind / task


def constraints(kind):
    if kind == "free":
        return "(0,0,0,0,0,0)"
    return "(0,0,0,0,-1,1,0)" if kind == "seven" else "(0,0,0,-1,1,0)"


def matrix(x, y=None):
    return xgb.DMatrix(x, label=y, nthread=1)


def fit_point(d, p, kind="poa"):
    cfg = {**PARAMS, "monotone_constraints": constraints(kind), **p}
    return xgb.train(cfg, d, num_boost_round=int(cfg.pop("n_estimators")))


def folds(t, kind, near=False):
    z = transform(data()[2], kind)
    for r, k, a, b in inner(t, near):
        i, train = ytrain(a, kind)
        j, val = yval(b, kind)
        yield r, k, i, j, train, val, matrix(z[i], train), matrix(z[j])


def predict_inner(sets, p, kind):
    for r, k, i, j, train, val, x, y in sets:
        mod = fit_point(x, p, kind)
        yield r, k, i, j, train, val, mod, mod.predict(y).astype(float)


def assess(sets, params, kind):
    se = np.zeros(3)
    n = np.zeros(3)
    for r, _, _, _, _, v, _, pred in predict_inner(sets, params, kind):
        se[r] += np.square(v - pred).sum()
        n[r] += len(v)
    return np.sqrt(se / n)


def evaluate(job, partition=None):
    task, kind, seed, clobber = job
    t, _v = index()[task] if partition is None else partition
    path = where(task, kind)
    path.mkdir(exist_ok=True, parents=True)
    if seed != SEED:
        path = path / f"seed_{seed}"
        path.mkdir(exist_ok=True)
    f = path / "best.json"
    if not clobber and f.exists():
        return task, kind, 0, "cached"
    start = monotonic()
    sets = list(folds(t, kind, near=group(task) == "near"))
    records = search(
        lambda p: assess(sets, p, kind), seed=seed, diverse=kind == "diverse"
    )
    best = min(records, key=lambda r: r["objective"])
    p = {key: best[key] for key in SPACE}
    inner_predictions = []
    for r, k, _, j, _, val, _, pred in predict_inner(sets, p, kind):
        inner_predictions.append(
            pd.DataFrame(
                {
                    "repeat": r,
                    "fold": k,
                    "group": j,
                    "reference": val,
                    "prediction": pred,
                }
            )
        )
    valid = pd.concat(inner_predictions, ignore_index=True)
    check = [
        metrics(g.reference, g.prediction)["rmse"] for _, g in valid.groupby("repeat")
    ]
    np.testing.assert_allclose(
        check, [best[f"r{i}"] for i in (1, 2, 3)], rtol=0, atol=2e-14
    )
    csv(valid, path / "inner.csv")
    tr = pd.DataFrame(records)
    tr.insert(0, "step", np.arange(1, BUDGET + 1))
    tr["best"] = tr.objective.cummin()
    csv(tr, path / "trace.csv")
    i, target = ytrain(t, kind)
    _raw, d, x, _y, _n = data()
    z = transform(x, kind)
    model = fit_point(matrix(z[i], target), p, kind)
    # No test output is read by the learner or by predict.
    p_all = model.predict(matrix(z)).astype(float)
    csv(
        pd.DataFrame(
            {
                "group": d.group,
                "role": np.where(np.isin(d.group, t), "train", "test"),
                "prediction": p_all,
            }
        ),
        path / "pred.csv",
    )
    if task in ("fixed", "full") and seed == SEED:
        dest = MODELS / task
        dest.mkdir(exist_ok=True, parents=True)
        model.save_model(dest / (kind + ".ubj"))
    duration = monotonic() - start
    write(
        f,
        {
            "task": task,
            "suite": group(task),
            "method": kind,
            "budget": BUDGET,
            "seed": seed,
            "inner_group_ids": t,
            "train_N": len(target),
            "code": best["code"],
            "objective": best["objective"],
            "step": records.index(best) + 1,
            "params": p,
            "calls": tr.calls.iloc[-1],
            "rescues": (tr.phase == "rescue").sum(),
            "constraints": constraints(kind),
            "training_seconds": round(duration, 3),
            "trace_sha256": digest(path / "trace.csv"),
        },
    )
    return task, kind, round(duration, 2), round(best["objective"], 6)


def run(jobs, fn, workers):
    start = monotonic()
    print("jobs", len(jobs), "workers", workers)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        fut = {ex.submit(fn, j): j for j in jobs}
        for count, f in enumerate(as_completed(fut), 1):
            try:
                print(
                    count,
                    "/",
                    len(jobs),
                    *f.result(),
                    "elapsed",
                    round(monotonic() - start, 1),
                    flush=True,
                )
            except Exception:
                print("ERROR", fut[f])
                for h in fut:
                    h.cancel()
                raise


def main():
    pa = argparse.ArgumentParser()
    pa.add_argument(
        "--suites", nargs="+", default=["fixed", "full", "cv", "source", "elastic"]
    )
    pa.add_argument("--kinds", nargs="+", default=["poa"], choices=TESTED)
    pa.add_argument("--workers", type=int, default=min(32, os.cpu_count() or 4))
    pa.add_argument("--seeds", type=int, nargs="+", default=[SEED])
    pa.add_argument("--redo", action="store_true")
    args = pa.parse_args()
    ROOT.mkdir(exist_ok=True, parents=True)
    write(
        ROOT / "space.json",
        {
            "grid": SPACE,
            "initial_indices": INITIAL,
            "seed": SEED,
            "population": 12,
            "budget": BUDGET,
        },
    )
    jobs = [
        (key, kind, seed, args.redo)
        for suite in args.suites
        for key, _, _ in parts(suite)
        for kind in args.kinds
        for seed in args.seeds
    ]
    run(jobs, evaluate, args.workers)


if __name__ == "__main__":
    main()
