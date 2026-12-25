"""Independent minimum reproduction using only blast.csv, the group map and the v4 models."""

import argparse

import numpy as np
import pandas as pd

from poa_typical.base import csv, data, metrics, typical
from poa_typical.distribution import QCOLS, crps, wis
from poa_typical.predict import COLUMNS

from .base import HERE, MODELS, OUT, arrays, select, tasks
from .bounded import LIMITS
from .direction import directed
from .engine import METHODS
from .interval import INTERVAL
from .learner import POINT

KEYS = select(["fixed", "full", "cv"])
SCORES = OUT / "standalone"


def export():
    _raw, d, _x, _y, _n = data()
    for key in ["fixed", "full"]:
        t, v = tasks()[key]
        folder = MODELS / key
        folder.mkdir(parents=True, exist_ok=True)
        tx, ty, tn, ta, th = arrays(t)
        np.savez_compressed(folder / "centres.npz", x=tx, y=ty, n=tn, a=ta, h=th)
        if key == "fixed":
            csv(
                d.iloc[v][["members", *COLUMNS]].rename(
                    columns={"members": "sample_id"}
                ),
                HERE / "examples" / "fixed_test.csv",
            )


def reproduce(include_intervals=True, only_fixed=False, bounded=False):
    models = LIMITS if bounded else METHODS
    distributions = ["capmat"] if bounded else METHODS
    folder = OUT / "standalone_limited" if bounded else SCORES
    raw, d, x, _y, _n = data()
    rows = []
    keys = KEYS[:2] if only_fixed else KEYS
    for key in keys:
        t, v = tasks()[key]
        o = d[["group", "members", "e_gpa", "y"]].copy()
        o["task"] = key
        o["role"] = np.where(np.isin(o.group, t), "train", "test")
        for method in models:
            if method == "guarded":
                continue
            a = pd.read_csv(POINT / method / key / "pred.csv")
            np.testing.assert_array_equal(o.role, a.role)
            np.testing.assert_array_equal(o.group, a.group)
            o[method] = a.prediction
            if method == "batch":
                p0 = (a.factor * a.tree + a.offset).to_numpy().clip(min=0)
        for ids in [t, v]:
            if not len(ids):
                continue
            if not bounded:
                o.loc[ids, "guarded"] = directed(
                    x[ids], o.mono.to_numpy()[ids], p0[ids], True
                )
            o.loc[ids, "typical"] = typical(ids)
        rows.append(o)
    wide = pd.concat(rows, ignore_index=True)
    csv(wide, folder / "predictions.csv")
    results = []
    if include_intervals:
        for key in keys:
            for method in distributions:
                for typ in ["typical", "event"]:
                    v = pd.read_csv(INTERVAL / method / typ / key / "pred.csv.gz")
                    np.testing.assert_allclose(
                        v.mu, wide[wide.task.eq(key)][method], atol=1.0e-12, rtol=0
                    )
    for (role, scope), g in wide.assign(
        scope=wide.task.where(~wide.task.str.startswith("cv_"), "cv3")
    ).groupby(["role", "scope"]):
        if role == "train" and scope == "cv3":
            continue
        for target, col in [("typical", "typical"), ("mean", "y"), ("event", "x50_m")]:
            block = (
                g if target != "event" else g.merge(raw[["group", "x50_m"]], on="group")
            )
            for method in models:
                row = dict(
                    scope=scope,
                    role=role,
                    target=target,
                    method=method,
                    **metrics(block[col], block[method]),
                )
                if include_intervals and target != "mean" and method in distributions:
                    quant = pd.concat(
                        [
                            pd.read_csv(
                                INTERVAL / method / target / key / "pred.csv.gz"
                            ).assign(task=key)
                            for key in g.task.unique()
                        ]
                    )
                    cut = block.merge(
                        quant, on=["task", "role", "group"], validate="many_to_one"
                    )
                    y0 = cut[col].to_numpy()
                    q = cut[QCOLS].to_numpy()
                    assert len(cut) == len(block)
                    row.update(
                        wis=wis(y0, q).mean(),
                        crps=crps(y0, q).mean(),
                        picp80=((q[:, 4] <= y0) & (y0 <= q[:, 14])).mean(),
                        mpiw80=(q[:, 14] - q[:, 4]).mean(),
                    )
                results.append(row)
    out = pd.DataFrame(results)
    csv(out, folder / "metrics.csv")
    print(
        out[
            (out.method == ("capmat" if bounded else "batch"))
            & (out.target == "typical")
        ]
        .round(6)
        .to_string(index=False)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--export-only", action="store_true")
    p.add_argument("--point-only", action="store_true")
    p.add_argument("--fixed-only", action="store_true")
    p.add_argument("--bounded", action="store_true")
    opt = p.parse_args()
    export()
    if not opt.export_only:
        reproduce(not opt.point_only, opt.fixed_only, opt.bounded)
