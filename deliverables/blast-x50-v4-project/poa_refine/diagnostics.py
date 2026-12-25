"""Explain error concentration, peer sensitivity, and the effect of label smoothing."""

import argparse

import numpy as np
import pandas as pd

from poa_typical.base import csv, data

from .review import CORE, REVIEW, evaluate, views


def analyze(core):
    root = CORE if core else REVIEW
    df = pd.read_csv(root / "predictions.csv.gz")
    d = data()[1]
    table = []
    peer = []
    domains = []
    smooth = []
    methods = [
        "poa",
        "mixed",
        "v2",
        "mild",
        "mono",
        "flex",
        "batch",
        "guarded",
        "joint_v2_material_raw",
        "wide_batch",
    ]
    for scope, role, z in views(df, core):
        if role != "test":
            continue
        part = z.copy()
        for fraction in np.linspace(0.0, 1.0, 5):
            part["reference"] = part.y + fraction * (part.typical - part.y)
            smooth.append(
                evaluate(
                    part, methods, "reference", scope, unit="interpolation"
                ).assign(fraction=fraction)
            )
        part["sq"] = (part.batch - part.typical) ** 2
        part["sq_poa"] = (part.poa - part.typical) ** 2
        part["sq_pre"] = (part.pre_batch - part.typical) ** 2
        part["sq_obs"] = (part.batch - part.y) ** 2
        part["recent"] = part.batch - part.pre_batch
        part["shift"] = part.typical - part.y
        part["abs_error"] = abs(part.batch - part.typical)
        reduced = (
            part.groupby("group")
            .agg(
                n=("batch", "size"),
                mean_target=("typical", "mean"),
                min_target=("typical", "min"),
                max_target=("typical", "max"),
                mean_batch=("batch", "mean"),
                min_batch=("batch", "min"),
                max_batch=("batch", "max"),
                worst_abs_m=("abs_error", "max"),
                sse=("sq", "sum"),
                sse_base=("sq_poa", "sum"),
                sse_obs=("sq_obs", "sum"),
            )
            .reset_index()
        )
        reduced["fraction_sse"] = reduced.sse / reduced.sse.sum()
        reduced["rmse"] = (reduced.sse / reduced.n) ** 0.5
        reduced["bias"] = reduced.mean_batch - reduced.mean_target
        reduced["rank"] = reduced.sse.rank(ascending=False, method="first").astype(int)
        reduced["scope"] = scope
        table.append(
            reduced.merge(
                d[["group", "members", "source", "e_gpa", "y", "observations"]],
                on="group",
            ).sort_values("rank")
        )
        for method in ["poa", "mixed", "v2", "flex", "pre_batch", "batch", "guarded"]:
            p = part[method]
            t = part.typical
            dp = p - p.groupby(part.group).transform("mean")
            dt = t - t.groupby(part.group).transform("mean")
            err = p - t
            ybar = err.groupby(part.group).transform("mean")
            a = np.mean(ybar**2)
            b = np.mean(dp**2)
            c = np.mean(dt**2)
            cov = np.mean(dp * dt)
            mse = np.mean(err**2)
            assert abs(a + b + c - 2 * cov - mse) < 1.0e-12
            peer.append(
                {
                    "scope": scope,
                    "method": method,
                    "n": len(part),
                    "mse": mse,
                    "condition_bias_sq": a,
                    "var_prediction": b,
                    "var_reference": c,
                    "covariance": cov,
                    "mean_focal_shift": abs(dp).mean(),
                    "max_reference_range": (
                        reduced.max_target - reduced.min_target
                    ).max(),
                    "rmse": mse**0.5,
                }
            )
        support = []
        for key in part.task.unique():
            a = df[df.task.eq(key)]
            train = d.iloc[a[a.role.eq("train")].group.to_numpy()]
            cols = ["s_b", "h_b", "b_d", "t_b", "pf", "x_b", "e_gpa", "t_d"]
            xx = d.iloc[a[a.role.eq("test")].group.to_numpy()]
            bad = (
                (xx[cols] < train[cols].min() - 1.0e-12)
                | (xx[cols] > train[cols].max() + 1.0e-12)
            ).any(axis=1)
            support.append(pd.DataFrame({"group": xx.group, "task": key, "bad": bad}))
        b = part.merge(
            pd.concat(support, ignore_index=True),
            on=["task", "group"],
            validate="one_to_one",
        )
        b["support"] = np.select(
            [b.train_same_e == 0, b.bad, b.train_same_e < 3],
            ["unseen_E", "out_of_range", "sparse_E"],
            default="within_marginal_ranges",
        )
        for level, h in b.groupby("support"):
            domains.append(evaluate(h, methods, "typical", scope).assign(support=level))
    csv(pd.concat(table, ignore_index=True), root / "influence.csv")
    csv(pd.DataFrame(peer), root / "decomposition.csv")
    csv(pd.concat(domains, ignore_index=True), root / "input_scope.csv")
    csv(pd.concat(smooth, ignore_index=True), root / "sensitivity.csv")
    print(
        pd.DataFrame(peer)
        .query("method in ['pre_batch','batch']")
        .round(7)
        .to_string(index=False)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--core", action="store_true")
    analyze(p.parse_args().core)
