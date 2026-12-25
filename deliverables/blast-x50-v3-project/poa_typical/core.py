"""Standalone summaries for the paper procedure, with no comparator results required."""

import numpy as np
import pandas as pd

from .base import FIELDS, OUT, csv, data, group, index
from .distribution import HI, LEVELS, LO, QCOLS, cdf
from .interval import ROOT
from .point import where
from .predict import Model
from .validate import evaluate, scores


def make():
    dest = OUT / "core"
    dest.mkdir(exist_ok=True, parents=True)
    raw = data()[0]
    summary = []
    groups = []
    lines = []
    for stage in ("fixed", "full"):
        result, conditions, obs = evaluate(raw, Model(stage))
        for a in (result, conditions, obs):
            a["subset"] = a.subset.map({"new": "test", "seen": "train"})
            a["task"] = stage
        summary.extend(result.to_dict(orient="records"))
        # Keep measured X50 in the audit tables only. A training-ready export
        # contains seven original inputs and one explicitly named derived target.
        for role, batch in conditions.groupby("subset"):
            name = f"{stage}_{role}_{len(batch)}.csv"
            ready = batch[["members", *FIELDS, "typical_m"]].rename(
                columns={"members": "sample_id", "typical_m": "x50_typical_m"}
            )
            csv(ready, OUT / "adjusted" / name)
        groups.append(conditions)
        lines.append(obs)
    folds = []
    labels = pd.read_csv(OUT / "outer_targets.csv.gz")
    for key, (_, v) in index().items():
        if group(key) != "cv":
            continue
        meta = labels[(labels.task == key) & (labels.role == "test")][
            ["group", "members", "n", "y", "typical", "batch_E"]
        ]
        z = meta.rename(columns={"y": "mean_m", "typical": "typical_m"}).reset_index(
            drop=True
        )
        np.testing.assert_array_equal(z.group, v)
        z["task"] = key
        z["stage"] = "cv"
        z["model"] = "poa"
        z["subset"] = "test"
        z["threshold_m"] = 0.20
        z["x50_typical_m"] = pd.read_csv(
            where(key, "poa") / "pred.csv"
        ).prediction.to_numpy()[v]
        for name, family in [("rq", "typical"), ("actual", "event")]:
            a = pd.read_csv(ROOT / name / key / "pred.csv.gz")
            q = a[(a.role == "test") & (a.variant == "complete")]
            np.testing.assert_array_equal(q.group, v)
            np.testing.assert_allclose(z.x50_typical_m, q.mu, rtol=0, atol=2.0e-12)
            q = q[QCOLS].to_numpy()
            z[[f"{family}_{k}_m" for k in QCOLS]] = q
            for k, j, h in zip(LEVELS, LO, HI):
                z[f"{family}_lo{k}_m"] = q[:, j]
                z[f"{family}_hi{k}_m"] = q[:, h]
            z[f"{family}_p_gt"] = 1.0 - cdf(0.20, q)
        folds.append(z)
    f = pd.concat(folds, ignore_index=True)
    h = f.merge(
        raw[["group", "sample_id", "x50_m"]], on="group", validate="many_to_many"
    )
    assert len(f) == 294 and len(h) == 330 and f.groupby("group").size().eq(3).all()
    for frame, ref, kind in [
        (f, "typical_m", "typical"),
        (f, "mean_m", None),
        (h, "x50_m", "event"),
    ]:
        summary.append({**scores(frame, ref, kind, "test"), "task": "cv"})
    tab = pd.DataFrame(summary)
    csv(tab, dest / "scores.csv")
    gcols = [
        "task",
        "subset",
        "group",
        "members",
        "n",
        "batch_E",
        "mean_m",
        "typical_m",
        "x50_typical_m",
        "typical_lo80_m",
        "typical_hi80_m",
        "typical_p_gt",
    ]
    rawcols = [
        "task",
        "subset",
        "group",
        "sample_id",
        "x50_m",
        "x50_typical_m",
        "event_lo80_m",
        "event_hi80_m",
        "event_p_gt",
    ]
    csv(pd.concat([*groups, f], ignore_index=True)[gcols], dest / "conditions.csv")
    csv(pd.concat([*lines, h], ignore_index=True)[rawcols], dest / "observations.csv")
    print(
        tab[
            [
                "stage",
                "subset",
                "target",
                "N",
                "rmse_m",
                "mae_m",
                "r2",
                "picp80",
                "mpiw80_m",
            ]
        ]
        .round(6)
        .to_string(index=False)
    )


if __name__ == "__main__":
    make()
