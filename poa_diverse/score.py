"""Align existing controls and selected predictions by task, role and exact input group."""

from unittest.mock import patch

import numpy as np
import pandas as pd

from comparison_v4 import score_interval as si
from comparison_v4.common import ALL
from comparison_v4.score_point import EXTRA, JOINKEY, block_metrics, view
from poa_refine.base import arrays
from poa_refine.verify import near, read, same
from poa_typical.base import config, csv, data, write
from poa_typical.distribution import QCOLS

from .train import METHOD, OUT, POINT
from .verify import CHECKS, DEST, SCORES, SELECTED, frozen

ORIGINAL = "original_batch"
HIST = [k for k in view("all") if k not in EXTRA]
MODELS = [SELECTED, ORIGINAL, *[k for k in HIST if k != "batch"], *EXTRA]
META = JOINKEY + ["members", "source", "e_gpa", "y", "typical"]
INDEX = ["scope", "role", "target", "method"]
KEYS = ["task", "role", "group", "method", "target"]


def compare_previous(tab, filename, methods, columns):
    before = read(CHECKS / filename)
    before = before[before.method.isin(methods)].replace(
        {"method": {"batch": ORIGINAL}}
    )
    current = tab[tab.method.isin(before.method.unique())]
    previous = before.set_index(INDEX)[columns].sort_index()
    actual = current.set_index(INDEX)[columns].sort_index()
    assert previous.index.equals(actual.index) and previous.index.is_unique
    near(previous.to_numpy(), actual.to_numpy())
    return len(previous)


def full_data(pt):
    raw, d, _x, y, _n = data()
    _, _, _, a, h = arrays(np.arange(98))
    g = d.copy()
    g["typical"] = a
    g["typical_minus_mean_m"] = a - y
    g["tree_train_m"] = h
    g["local_train_m"] = 0.70 * a + 0.30 * y
    g["status"] = np.select(
        [g.n == 1, g.maximum == g.minimum],
        ["single", "repeat_same"],
        default="repeat_different",
    )
    g["fit_full_m"] = read(POINT / METHOD / "full" / "pred.csv").prediction
    f = pt[pt.task.eq("fixed")].sort_values("group")
    same(g.group, f.group)
    same(g.split.eq("test"), f.role.eq("test"))
    g["fixed_role"] = f.role.to_numpy()
    g["fixed_typical"] = f.typical.to_numpy()
    g["fixed_prediction_m"] = f[SELECTED].to_numpy()
    g["fixed_tree_train_m"] = f.tree_train_m.to_numpy()
    g["fixed_local_train_m"] = f.local_train_m.to_numpy()
    o = raw.merge(
        g[
            [
                "group",
                "members",
                "source",
                "n",
                "y",
                "status",
                "fixed_role",
                "fixed_typical",
                "typical",
                "tree_train_m",
                "local_train_m",
            ]
        ],
        on="group",
        validate="many_to_one",
    )
    o["typical_minus_observed_m"] = o.typical - o.x50_m
    assert (
        len(o),
        len(g),
        int((g.n > 1).sum()),
        int((g.maximum > g.minimum).sum()),
    ) == (110, 98, 8, 7)
    csv(g, SCORES / "conditions.csv")
    csv(o, SCORES / "observations.csv")
    csv(g[g.n > 1], SCORES / "repeated_inputs.csv")


def points():
    allrows = pd.concat(
        [read(DEST / key / "point.csv.gz") for key in ALL], ignore_index=True
    )
    assert len(allrows) == 201 * 98 and not allrows.duplicated(JOINKEY).any()
    assert (
        allrows.loc[allrows.role.eq("test"), ["tree_train_m", "local_train_m"]]
        .isna()
        .all()
        .all()
    )
    csv(allrows, SCORES / "selected_train_test.csv.gz")
    full_data(allrows)
    z = allrows[allrows.role.eq("test") | allrows.task.eq("fixed")].copy()
    old = read(CHECKS / "point_cases.csv.gz")
    assert len(z) == len(old) == 4018
    a = z.set_index(JOINKEY).sort_index()
    b = old.set_index(JOINKEY).sort_index()
    assert a.index.equals(b.index)
    for field in ("members", "source", "seen_E"):
        same(a[field], b[field])
    for field in ("e_gpa", "y", "typical"):
        near(a[field], b[field])
    z = z.merge(
        old[JOINKEY + HIST + ["repeat", "fold"]].rename(columns={"batch": ORIGINAL}),
        on=JOINKEY,
        validate="one_to_one",
    )
    assert len(z) == 4018 and len(set(MODELS)) == len(MODELS) == 49
    z["repeat"] += 20 * z.task.str.startswith("fresh_")
    csv(z, SCORES / "point_cases.csv.gz")
    raw = data()[0][["group", "sample_id", "x50_m"]]
    ev = z.merge(raw, on="group", validate="many_to_many")
    assert len(ev) == 4510 and not ev.duplicated(["task", "sample_id"]).any()
    result = []
    reps = []
    folds = []
    for target, frame, ref in [
        ("typical", z, "typical"),
        ("mean", z, "y"),
        ("event", ev, "x50_m"),
    ]:
        for scope, keys in si.SCOPE.items():
            part = frame[frame.task.isin(keys)]
            for role, w in part.groupby("role"):
                result.append(
                    block_metrics(w, MODELS, ref).assign(
                        target=target, scope=scope, role=role
                    )
                )
            if scope == "all40":
                assert part.repeat.nunique() == 40
                for r, w in part.groupby("repeat"):
                    assert len(w) == (110 if target == "event" else 98)
                    assert w["sample_id" if target == "event" else "group"].is_unique
                    reps.append(
                        block_metrics(w, MODELS, ref).assign(target=target, repeat=r)
                    )
        for (key, role), w in frame.groupby(["task", "role"]):
            folds.append(
                block_metrics(w, MODELS, ref).assign(target=target, task=key, role=role)
            )
    scores = pd.concat(result, ignore_index=True)
    count = compare_previous(
        scores, "point_metrics.csv", HIST, ["N", "rmse", "mae", "r2"]
    )
    ref = read(CHECKS / "optimizer_seed_metrics.csv")
    ref = ref[
        (ref.model == "batch")
        & (ref.method == "POA-diverse")
        & (ref.budget == 240)
        & (ref.seed == 20260)
    ]
    ix = ["scope", "target"]
    prev = ref.set_index(ix)
    sel = scores[(scores.method == SELECTED) & (scores.role == "test")].set_index(ix)
    assert len(prev) == 4
    near(
        sel.loc[prev.index, ["N", "rmse", "mae", "r2"]],
        prev[["N", "rmse", "mae", "r2"]],
    )
    csv(scores, SCORES / "point_metrics.csv")
    csv(pd.concat(reps, ignore_index=True), SCORES / "point_repeats.csv")
    csv(pd.concat(folds, ignore_index=True), SCORES / "point_folds.csv")
    print(
        scores[scores.method.eq(SELECTED)][
            ["scope", "role", "target", "N", "rmse", "mae", "r2"]
        ].to_string(index=False)
    )
    print(
        scores.query('scope=="all40" and target=="typical"')
        .sort_values("rmse")[["method", "rmse", "mae", "r2"]]
        .head(10)
        .to_string(index=False)
    )
    return z, count


def intervals(z):
    pred = pd.concat(
        [read(DEST / key / "interval.csv.gz") for key in ALL], ignore_index=True
    )
    old = read(CHECKS / "interval_quantiles.csv.gz")
    keep = ["batch", "direct", "direct_cal", "rq"]
    old = old[old.method.isin(keep)].replace({"method": {"batch": ORIGINAL}})
    q = pd.concat([pred, old], ignore_index=True)
    assert (
        q.method.nunique() == 9 and len(q) == 4018 * 18 and not q.duplicated(KEYS).any()
    )
    csv(q, SCORES / "interval_quantiles.csv.gz")
    with patch.object(si, "meta", lambda: z[META]):
        cases = si.enrich(q)
    assert len(cases) == (4018 + 4510) * 9
    cases["repeat"] += 20 * cases.task.str.startswith("fresh_")
    csv(cases.drop(columns=QCOLS), SCORES / "interval_cases.csv.gz")
    result = []
    for scope, keys in si.SCOPE.items():
        sub = cases[cases.task.isin(keys)]
        result.append(si.score(sub, ["role"]).assign(scope=scope))
        if scope == "all40":
            r = si.score(sub, ["repeat"])
            same(r.N, np.where(r.target.eq("typical"), 98, 110))
            csv(r, SCORES / "interval_repeats.csv")
    s = pd.concat(result, ignore_index=True)
    count = compare_previous(
        s,
        "interval_metrics.csv",
        keep,
        [
            "N",
            "wis",
            "crps",
            "brier",
            "prob",
            *[f"{m}{p}" for m in ("picp", "mpiw", "hits") for p in si.LEVELS],
        ],
    )
    csv(s, SCORES / "interval_metrics.csv")
    csv(si.score(cases, ["task", "role"]), SCORES / "interval_folds.csv")
    print(
        s.query('scope=="all40"')[
            ["target", "method", "N", "wis", "crps", "picp80", "mpiw80", "picp95"]
        ].to_string(index=False)
    )
    return count


def main():
    assert __debug__
    frozen()
    assert config(OUT / "verified.json")["tpe_searches"] == 404
    z, pt = points()
    qs = intervals(z)
    write(
        OUT / "alignment.json",
        {
            "control_point_rows_checked": pt,
            "control_interval_rows_checked": qs,
            "selected_historical_score_rows_checked": 4,
            "point_methods": 49,
            "interval_methods": 9,
            "n_groups": 98,
            "n_events": 110,
            "repeats": 40,
        },
    )


if __name__ == "__main__":
    main()
