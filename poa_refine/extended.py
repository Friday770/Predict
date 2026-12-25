"""Score held-out quantiles against both planned targets on repeated partitions."""

from argparse import ArgumentParser

import numpy as np
import pandas as pd

from poa_typical.base import csv, data
from poa_typical.distribution import QCOLS, cdf

from .base import OUT, select, tasks
from .engine import METHODS
from .interval import INTERVAL
from .review import REVIEW, summarize_dist

SUITES = {
    "cv20": (["cv", "cv_more"], ["batch", "guarded"], 20),
    "fresh20": (["fresh"], ["batch"], 20),
    "balanced": (["balanced"], ["batch"], 20),
    "near": (["near"], ["batch"], 5),
}


def plan(core=False, bounded=False):
    for key in select(["fixed", "full", "cv"]):
        for kind in ["capmat"] if bounded else METHODS:
            for form in ["typical", "event"]:
                yield key, kind, form
    if not core:
        for suites, kinds, _ in SUITES.values():
            for key in select([s for s in suites if s != "cv"]):
                for kind in ["capmat"] if bounded else kinds:
                    for form in ["typical", "event"]:
                        yield key, kind, form


def read_set(key, kind, form, p):
    ids = tasks()[key][1]
    path = INTERVAL / kind / form / key / "pred.csv.gz"
    frame = pd.read_csv(path)
    assert len(frame) == 98 and frame.group.is_unique
    test = frame.loc[frame.role.eq("test")].sort_values("group")
    np.testing.assert_array_equal(test.group, ids)
    check = p.loc[ids]
    np.testing.assert_allclose(test.mu, check[kind], atol=1e-12, rtol=0)
    q = test[QCOLS].to_numpy()
    assert np.isfinite(q).all() and q.min() >= 0 and np.diff(q, axis=1).min() >= 0
    test["p_gt_020"] = 1.0 - cdf(0.2, q)
    for c in ("typical", "y", "members", "repeat", "fold"):
        test[c] = check[c].to_numpy()
    return test.assign(task=key, method=kind, target=form)


def run(plus=False):
    rows, folds, totals, repetitions = [], [], [], []
    obs = data()[0][["group", "x50_m"]]
    fields = [
        "task",
        "role",
        "group",
        "typical",
        "y",
        "members",
        "repeat",
        "fold",
        "batch",
        "guarded",
    ]
    if plus:
        fields.append("capmat")
    f = pd.read_csv(REVIEW / "predictions.csv.gz", usecols=fields)
    points = {k: v.set_index("group") for k, v in f[f.role.eq("test")].groupby("task")}
    for scope, (suites, kinds, repeats) in SUITES.items():
        for kind in kinds + (["capmat"] if plus else []):
            for form in ["typical", "event"]:
                b = pd.concat(
                    [read_set(k, kind, form, points[k]) for k in select(suites)],
                    ignore_index=True,
                )
                assert (
                    len(b) == repeats * 98
                    and b.groupby("group").size().eq(repeats).all()
                )
                rows.append(b.assign(scope=scope))
                event = b.merge(obs, on="group", validate="many_to_many")
                assert len(event) == repeats * 110
                forms = [
                    (event, "x50_m", form if form == "event" else "typical_for_event")
                ]
                if form == "typical":
                    forms.append((b, "typical", form))
                for frame, field, target in forms:

                    def score(z, kind=kind, target=target, scope=scope, field=field):
                        return summarize_dist(z, kind, target, scope, "test", field)

                    totals.append(score(frame))
                    for key, section in frame.groupby("task"):
                        folds.append(dict(score(section), task=key))
                    for r, section in frame.groupby("repeat"):
                        repetitions.append(dict(score(section), repeat=r))
    scores = pd.DataFrame(totals)
    csv(scores, REVIEW / "interval_extended.csv")
    csv(pd.DataFrame(folds), REVIEW / "interval_per_fold.csv")
    csv(pd.DataFrame(repetitions), REVIEW / "interval_per_repeat.csv")
    csv(pd.concat(rows, ignore_index=True), REVIEW / "quantiles_extended.csv.gz")
    csv(
        pd.concat([pd.read_csv(REVIEW / "intervals.csv"), scores], ignore_index=True),
        OUT / "interval_summary.csv",
    )
    print(
        scores[
            [
                "scope",
                "method",
                "target",
                "N",
                "picp80",
                "mpiw80",
                "picp95",
                "mpiw95",
                "wis",
            ]
        ]
        .round(5)
        .to_string(index=False)
    )


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("--plus", action="store_true")
    run(cli.parse_args().plus)
