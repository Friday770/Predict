"""Metric scopes. References are created after all prediction arrays have been saved."""

import numpy as np
import pandas as pd

from retrain.base import arr, csv, scores
from retrain.clean import VERSIONS, reduce


def references(d, jobs):
    rows = []
    for i, (name, r, k, t, v) in enumerate(jobs):
        if not len(v):
            continue
        assert len(set(t) & set(v)) == 0
        subset = d.iloc[v]
        x, y, n, _ = arr(subset)
        a = subset[["group", "members", "n", "e_gpa", "source"]].copy()
        a["suite"] = name
        a["repeat"] = r
        a["fold"] = k
        a["split"] = i
        for version in VERSIONS:
            a[version] = reduce(x, y, n, version)
        a["reference_batch_n"] = a.groupby("e_gpa").group.transform("size")
        rows.append(a)
    z = pd.concat(rows, ignore_index=True)
    assert not z.duplicated(["suite", "repeat", "group"]).any()
    return z


def aggregate(y, p):
    e = p - y[:, None]
    mse = np.mean(e**2, 0)
    return np.column_stack(
        [
            np.sqrt(mse),
            np.abs(e).mean(0),
            1 - mse / y.var(),
            e.mean(0),
            (np.abs(e) <= 0.05).mean(0),
        ]
    )


def summary(raw, ref, preds, desc):
    # desc has one row per column of preds. Observation expansion never refits.
    assert (
        len(ref) == len(preds)
        and len(desc) == preds.shape[1]
        and np.isfinite(preds).all()
    )
    assessments = []
    for name, f in ref.groupby("suite"):
        ix = f.index.to_numpy()
        pred = preds[ix]
        raw_joined = (
            f[["group"]]
            .assign(pos=np.arange(len(f)))
            .merge(raw[["group", "x50_m"]], on="group")
        )
        batch = f.groupby(["split", "e_gpa"], sort=False).ngroup().to_numpy()
        design = np.eye(batch.max() + 1)[batch].T
        design /= design.sum(1, keepdims=True)
        reviews = [(version, f[version].to_numpy(), pred) for version in VERSIONS]
        reviews += [
            ("event", raw_joined.x50_m.to_numpy(), pred[raw_joined.pos]),
            ("batch", design @ f.observed, design @ pred),
        ]
        for unit, y, p in reviews:
            stat = aggregate(np.asarray(y), p)
            detail = desc.copy().reset_index(drop=True)
            detail.insert(0, "reference", unit)
            detail.insert(0, "suite", name)
            detail["n"] = len(y)
            detail["repeats"] = f["repeat"].nunique()
            detail[["rmse", "mae", "r2", "bias_m", "within_5cm"]] = stat
            assessments.append(detail)
    return pd.concat(assessments, ignore_index=True)


def detail_metrics(z, pred_names, where):
    data = []
    for (s, r), f in z.groupby(["suite", "repeat"]):
        for col, unit in pred_names.items():
            data.append(
                {
                    "suite": s,
                    "repeat": r,
                    "model": col,
                    "unit": unit,
                    **scores(f[unit], f[col]),
                }
            )
    csv(pd.DataFrame(data), where)
