"""Exact peer-set sensitivity and incremental skill within rock modulus strata.

The same held-out focal cases, point predictions before projection, and fitted
models are retained. Only the subset of eligible held-out peers is varied.
"""

from argparse import ArgumentParser
from itertools import combinations
from math import comb

import numpy as np
import pandas as pd

from poa_typical.base import csv, data
from retrain.clean import links

from .review import REVIEW, views


def counterfactual(part, methods):
    """Average over every 1-, 2- or 3-case subset in the eligible cohort.

    We use the same total weight for each focal query, irrespective of the
    count of peer subsets. The unmodified full-cohort reference and predictions
    from the original experiment are retained as a fourth scenario.
    """
    x = data()[2]
    out = []
    for (key, e), g in part.groupby(["task", "e_gpa"]):
        n = len(g)
        if n < 3:
            continue
        assert (g.batch_E == n).all()
        ids = g.group.to_numpy()
        A = links(x[ids])
        labels = g.y.to_numpy()
        pre = g[
            ["y", "pre_batch"] + (["pre_capmat"] if "capmat" in methods else [])
        ].to_numpy()
        old = g[
            ["typical", "batch"] + (["capmat"] if "capmat" in methods else [])
        ].to_numpy()
        for m in (1, 2, 3):
            ix = np.array(list(combinations(range(n), m)))
            W = A[ix[:, :, None], ix[:, None, :]] / m
            eye = np.eye(m)
            mat = eye + 9.0 * (W.sum(2)[:, :, None] * eye - W)
            z = pre[ix]
            med = np.median(z, axis=1, keepdims=True)
            s = np.linalg.solve(mat, z.clip(med - 0.1, med + 0.1))
            weight = 1.0 / comb(n - 1, m - 1)
            if m == 3:
                test = np.zeros_like(pre)
                np.add.at(test, ix, s * weight)
                np.testing.assert_allclose(old, test, atol=3.0e-14, rtol=0)
            # Flat graph has inverse 0.1 I + 0.9 J / m. Each candidate focal
            # row gets its own monotonic initial prediction.
            peers = g.pre_batch.to_numpy()[ix]
            a = np.broadcast_to(peers[:, None, :], (len(ix), m, m)).copy()
            a[:, np.arange(m), np.arange(m)] = g.mono.to_numpy()[ix]
            center = np.median(a, axis=2, keepdims=True)
            b = a.clip(center - 0.1, center + 0.1)
            guarded = 0.1 * np.diagonal(b, axis1=1, axis2=2) + 0.9 * b.mean(2)
            cols = {
                "task": key,
                "e_gpa": e,
                "group": ids[ix].ravel(),
                "cohort": m,
                "eligible": n,
                "weight": weight,
                "y": labels[ix].ravel(),
                "typical": s[:, :, 0].ravel(),
                "batch": s[:, :, 1].ravel(),
                "guarded": guarded.ravel(),
                "flex": g.flex.to_numpy()[ix].ravel(),
            }
            if "capmat" in methods:
                cols["capmat"] = s[:, :, 2].ravel()
            out.append(pd.DataFrame(cols))
        out.append(
            g[["task", "e_gpa", "group", "y", "typical", *methods]].assign(
                cohort=0, weight=1.0, eligible=n
            )
        )
    return pd.concat(out, ignore_index=True)


def run(plus):
    cols = ["batch", "guarded", "flex"] + (["capmat"] if plus else [])
    baselines = [
        "typical_e",
        "poa",
        "mixed",
        "v2",
        *cols,
        "pre_batch",
        "joint_v2_material_raw",
        "equal",
    ]
    f = pd.read_csv(REVIEW / "predictions.csv.gz")
    events = data()[0][["group", "sample_id", "x50_m"]]
    outcomes, layers, details, size = [], [], [], []
    for scope, role, part in views(f):
        if role != "test" or scope == "ward":
            continue
        for ref in ["typical", "y", "x50_m"]:
            h = part if ref != "x50_m" else part.merge(events, on="group")
            y = h[ref]
            denom = ((y - y.mean()) ** 2).sum()
            dy = y - h.groupby("e_gpa")[ref].transform("mean")
            sst = (dy * dy).sum()
            ss0 = ((y - h.typical_e) ** 2).sum()
            for m in baselines:
                err = h[m] - y
                sse = (err * err).sum()
                within = err - err.groupby(h.e_gpa).transform("mean")
                inside = (within * within).sum()
                between = (err.groupby(h.e_gpa).transform("mean") ** 2).sum()
                assert abs(sse - inside - between) < 1.0e-10
                layers.append(
                    {
                        "scope": scope,
                        "target": ref,
                        "method": m,
                        "N": len(h),
                        "r2": 1 - sse / denom,
                        "between_e_fraction": 1 - sst / denom,
                        "within_e_centered_r2": 1 - inside / sst,
                        "skill_vs_training_e_mean": 1.0 - sse / ss0,
                        "rmse": np.sqrt(sse / len(h)),
                        "between_e_error_mse": between / len(h),
                        "within_e_error_mse": inside / len(h),
                    }
                )
        if scope not in ("fixed", "cv3", "cv20", "fresh20", "near", "balanced"):
            continue
        df = counterfactual(part, cols)
        details.append(df.assign(scope=scope))
        for i, g in df.groupby("cohort"):
            w = g.weight.to_numpy()
            cnt = g.groupby(["task", "group"]).weight.sum()
            np.testing.assert_allclose(cnt, 1.0, atol=1.0e-12, rtol=0)
            assert len(cnt) == (part.batch_E >= 3).sum()
            for target in ["typical", "y"]:
                val = g[target].to_numpy()
                v0 = np.average((val - np.average(val, weights=w)) ** 2, weights=w)
                for name in cols:
                    err = g[name].to_numpy() - val
                    mse = np.average(err**2, weights=w)
                    outcomes.append(
                        {
                            "scope": scope,
                            "cohort": i,
                            "target": target,
                            "method": name,
                            "focal": len(cnt),
                            "cases": len(g),
                            "rmse": np.sqrt(mse),
                            "mae": np.average(abs(err), weights=w),
                            "r2": 1.0 - mse / v0,
                        }
                    )
        for level, g in part.groupby("batch_E"):
            size.append(
                {
                    "scope": scope,
                    "same_e_count": level,
                    "n": len(g),
                    "share": len(g) / len(part),
                    "mean_target_change": abs(g.typical - g.y).mean(),
                    "mean_prediction_change": abs(g.batch - g.pre_batch).mean(),
                }
            )
    tab = pd.DataFrame(outcomes)
    path = REVIEW / "peers"
    csv(pd.DataFrame(layers), path / "within_e.csv")
    csv(tab, path / "scores.csv")
    csv(pd.DataFrame(size), path / "support.csv")
    csv(pd.concat(details, ignore_index=True), path / "choices.csv.gz")
    print(
        tab[(tab.scope.isin(["cv20", "fresh20"])) & (tab.method == "batch")]
        .round(5)
        .to_string(index=False)
    )
    print(
        pd.DataFrame(layers)
        .query("target=='typical' and scope=='cv20'")
        .round(5)
        .to_string(index=False)
    )


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("--plus", action="store_true")
    run(cli.parse_args().plus)
