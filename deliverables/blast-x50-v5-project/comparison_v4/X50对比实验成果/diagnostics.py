"""Summarize by size and by the number of same-E entries. No training or selection."""

from argparse import ArgumentParser

import numpy as np
import pandas as pd

from poa_typical.base import csv, data

from .display import DIST
from .score_interval import SCOPE, SCORES

SIZE_LABELS = ("≤0.20 m", "0.20–0.45 m", ">0.45 m")
COUNT_LABELS = ("1", "2", "≥3")
KEY = ["task", "group"]


def digest_by_range(frame, models, subset, field):
    rows = []
    for (target, level), s in frame.groupby(
        ["target", field], observed=True, sort=True
    ):
        key = "batch"
        for m in models:
            d = s[m] - s.ref
            item = {
                "scope": subset,
                "target": target,
                "segment": field,
                "part": level,
                "method": m,
                "N": len(d),
                "groups": s.group.nunique(),
                "mean_batch": s[key].mean(),
                "mean_obs": s.ref.mean(),
                "rmse": np.sqrt(np.square(d).mean()),
                "mae": abs(d).mean(),
                "bias": d.mean(),
                "mean_adjustment": abs(s.y - s.typical).mean(),
            }
            rows.append(item)
    return rows


def summary(first=False):
    source = "point_ablation_cases" if first else "point_cases"
    p = pd.read_csv(SCORES / (source + ".csv.gz"))
    q = pd.read_csv(SCORES / "interval_cases.csv.gz", keep_default_na=False)
    p = p.loc[p.role.eq("test")].copy()
    assert not p.duplicated(KEY).any()
    p["size_band"] = pd.cut(p.batch, [-np.inf, 0.20, 0.45, np.inf], labels=SIZE_LABELS)
    n = p.groupby(["task", "e_gpa"]).group.transform("size")
    p["members_E"] = pd.cut(n, [0, 1, 2, np.inf], labels=COUNT_LABELS)
    p["support"] = np.where(p.seen_E, "训练集有同 E", "训练集无同 E")
    features = ["size_band", "members_E", "support"]
    raw, groups, *_ = data()
    rep = groups[groups.n > 1].copy()
    rep["span_m"] = rep.maximum - rep.minimum
    assert len(rep) == 8 and (rep.span_m > 0).sum() == 7
    csv(rep, SCORES / "repeated_inputs.csv")
    pooled = pd.concat(
        [
            p.assign(target="typical", ref=p.typical),
            p.merge(raw[["group", "x50_m"]], on="group")
            .rename(columns={"x50_m": "ref"})
            .assign(target="event"),
        ],
        ignore_index=True,
    )
    iq = q.loc[q.role.eq("test") & q.method.isin(DIST)].merge(
        p[KEY + features], on=KEY, validate="many_to_one"
    )
    assert len(iq) == len(pooled) * len(DIST)
    models = ["poa", "no_batch", "batch", "joint_v2_material_raw", "equal"]
    rows = []
    intervals = []
    obs = []
    for scope, keys in SCOPE.items():
        sub = pooled[pooled.task.isin(keys)]
        part = iq[iq.task.isin(keys)]
        ref = p[p.task.isin(keys)]
        change = abs(ref.typical - ref.y)
        obs.append(
            {
                "scope": scope,
                "N": len(ref),
                "mean_change": change.mean(),
                "median_change": change.median(),
                "p90_change": change.quantile(0.9),
                "max_change": change.max(),
                "max_case": ref.loc[change.idxmax(), "members"],
                "unchanged": (change < 1.0e-12).sum(),
                "above_3cm": (change > 0.03 + 1.0e-12).sum(),
                "above_10cm": (change > 0.10 + 1.0e-12).sum(),
                "unseen_e": (~ref.seen_E).sum(),
            }
        )
        for col in features:
            ptab = pd.DataFrame(digest_by_range(sub, models, scope, col))
            counts = ptab.groupby(["target", "method"]).N.sum()
            assert all(c == (sub.target == t).sum() for (t, _), c in counts.items())
            rows.append(ptab)
            out = (
                part.groupby(["target", col, "method"], observed=True)
                .agg(
                    N=("group", "size"),
                    groups=("group", "nunique"),
                    picp80=("hit80", "mean"),
                    mpiw80=("mpiw80", "mean"),
                    wis=("wis", "mean"),
                    picp85=("hit85", "mean"),
                    picp90=("hit90", "mean"),
                    picp95=("hit95", "mean"),
                    crps=("crps", "mean"),
                    brier=("brier", "mean"),
                )
                .reset_index()
            )
            assert len(part) == out.N.sum()
            intervals.append(
                out.rename(columns={col: "part"}).assign(scope=scope, segment=col)
            )
    a, b = pd.concat(rows, ignore_index=True), pd.concat(intervals, ignore_index=True)
    s = pd.DataFrame(obs)
    csv(a, SCORES / "point_strata.csv")
    csv(b, SCORES / "interval_strata.csv")
    csv(s, SCORES / "reference_changes.csv")
    print(s.round(6).to_string(index=False))
    print(
        b[(b.scope == "all40") & (b.method == "batch")].round(5).to_string(index=False)
    )
    print(
        a[
            (a.scope == "all40")
            & (a.target == "typical")
            & a.method.isin(["batch", "no_batch"])
        ]
        .round(5)
        .to_string(index=False)
    )


if __name__ == "__main__":
    args = ArgumentParser()
    args.add_argument("--early", action="store_true")
    summary(args.parse_args().early)
