"""Sensitivity check: an extra training-only rule to avoid unused monotone features."""

import argparse
from time import monotonic

import numpy as np
import pandas as pd

from .base import (
    MODELS,
    csv,
    data,
    digest,
    group,
    index,
    parts,
    transform,
    write,
    ytrain,
)
from .pelican import SPACE, params
from .point import fit_point, folds, matrix, predict_inner, run, where

THRESHOLD = 0.001


def endpoints(z, train, query):
    parts = []
    for j in [3, 4]:
        for val in (z[train, j].min(), z[train, j].max()):
            a = z[query].copy()
            a[:, j] = val
            parts.append(a)
    return matrix(np.concatenate(parts))


def changes(m, probe):
    lo, hi, low, high = m.predict(probe).astype(float).reshape(4, -1)
    pf = lo - hi
    xb = high - low
    assert np.min(np.minimum(pf, xb)) >= -1.0e-7
    return pf, xb


def one(job):
    task, base, redo = job
    kind = "resp_" + base
    dest = where(task, kind)
    dest.mkdir(exist_ok=True, parents=True)
    if (dest / "best.json").exists() and not redo:
        return task, base, 0, "cached"
    start = monotonic()
    t, _v = index()[task]
    z = transform(data()[2])
    n = len(z)
    ids = np.arange(n)
    _, y = ytrain(t, base)
    d = matrix(z[t], y)
    check = endpoints(z, t, t)
    tr = pd.read_csv(where(task, base) / "trace.csv")
    counts = []
    for code in tr.code:
        mod = fit_point(d, params(SPACE, code))
        pf, xb = changes(mod, check)
        counts.append(
            {
                "pf_min": pf.min(),
                "xb_min": xb.min(),
                "pf_median": np.median(pf),
                "xb_median": np.median(xb),
                "pf_count": (pf >= THRESHOLD).sum(),
                "xb_count": (xb >= THRESHOLD).sum(),
                "both": (np.minimum(pf, xb) >= THRESHOLD).sum(),
            }
        )
    tr = pd.concat([tr, pd.DataFrame(counts)], axis=1)
    best = tr.sort_values(
        ["both", "objective", "step"], ascending=[False, True, True]
    ).iloc[0]
    csv(tr, dest / "trace.csv")
    p = params(SPACE, int(best.code))
    model = fit_point(d, p)
    predicted = model.predict(matrix(z)).astype(float)
    pf, xb = changes(model, endpoints(z, t, ids))
    csv(
        pd.DataFrame(
            {
                "group": ids,
                "role": np.where(np.isin(ids, t), "train", "test"),
                "prediction": predicted,
                "pf_span": pf,
                "xb_span": xb,
            }
        ),
        dest / "pred.csv",
    )
    if task in ("fixed", "full"):
        model.save_model(MODELS / task / (kind + ".ubj"))
    valid = []
    for r, k, _, j, _, val, _, pred in predict_inner(folds(t, base), p, base):
        valid.append(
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
    csv(pd.concat(valid, ignore_index=True), dest / "inner.csv")
    duration = monotonic() - start
    write(
        dest / "best.json",
        {
            "task": task,
            "suite": group(task),
            "method": kind,
            "budget": len(tr),
            "seed": 20260,
            "threshold_m": THRESHOLD,
            "inner_group_ids": t,
            "train_N": len(t),
            "code": int(best.code),
            "objective": best.objective,
            "params": p,
            "step": int(best.step),
            "eligible_rows": int(best.both),
            "all_passing_options": int((tr.both == len(t)).sum()),
            "calls": int(tr.calls.iloc[-1]),
            "rescues": int((tr.phase == "rescue").sum()),
            "training_seconds": duration,
            "trace_sha256": digest(dest / "trace.csv"),
        },
    )
    return task, kind, round(duration, 2), [int(best.both), len(t), best.objective]


if __name__ == "__main__":
    pa = argparse.ArgumentParser()
    pa.add_argument("--workers", type=int, default=12)
    pa.add_argument("--suites", nargs="+", default=["fixed", "full", "cv"])
    pa.add_argument("--redo", action="store_true")
    args = pa.parse_args()
    run(
        [
            (j, k, args.redo)
            for s in args.suites
            for j, _, _ in parts(s)
            for k in ("poa", "mixed")
        ],
        one,
        args.workers,
    )
