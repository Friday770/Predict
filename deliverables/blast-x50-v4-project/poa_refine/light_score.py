"""Single-case, direct-bound POA benchmark and its controls on exactly paired test records."""

import argparse

import numpy as np
import pandas as pd

from poa_typical.base import csv, data, digest, write

from .base import HERE, MODELS, OUT, arrays, select, tasks
from .bounded import response
from .core import KEYS
from .learner import POINT
from .review import evaluate, views

PROTOCOL = "796e6cb7b5bcf87bd85622ec4d297d74eebca68f6f1a11bee941c7b24ca7e9d0"
PATH = OUT / "lightmat"


def run(core=False):
    assert digest(HERE / "轻度单行.md") == PROTOCOL
    raw, d, *_ = data()
    small = OUT / "standalone_light"
    keys = KEYS if core else select(["all"])
    sets = []
    for key in keys:
        t, v = tasks()[key]
        res = pd.read_csv(POINT / "lightmat" / key / "pred.csv")
        np.testing.assert_array_equal(res.group, np.arange(98))
        np.testing.assert_array_equal(res[res.role == "test"].group, v)
        np.testing.assert_allclose(
            res.prediction,
            np.maximum(0, res.tree * res.factor + res.offset),
            atol=1e-13,
            rtol=0,
        )
        a = d[["group", "members", "n", "y", "e_gpa"]].copy()
        a["task"] = key
        a["role"] = res.role
        a["lightmat"] = res.prediction
        for ids in [t, v]:
            if len(ids):
                ar = arrays(ids)
                a.loc[ids, "typical"] = ar[3]
                a.loc[ids, "light"] = response(ar)
        sets.append(a)
    batch = pd.concat(sets, ignore_index=True)
    out = small if core else PATH
    names = ["lightmat"]
    if not core:
        from .fit_moderate import CANDIDATES
        from .fit_moderate import PATH as ALT

        ext = pd.read_csv(ALT / "predictions.csv.gz")
        cols = ["task", "group", "role"]
        z = batch.merge(ext, on=cols, validate="one_to_one")
        assert len(z) == len(batch) == len(ext) == 49588
        for k in ["n", "y", "e_gpa", "light", "typical"]:
            np.testing.assert_allclose(z[k + "_x"], z[k + "_y"], atol=1.0e-12, rtol=0)
        batch = batch.merge(
            ext[[*cols, "repeat", "fold", "suite", "source", *CANDIDATES]],
            on=cols,
            validate="one_to_one",
        )
        names.extend(CANDIDATES)
    csv(batch, out / "predictions.csv.gz")
    csv(batch[batch.task.eq("fixed")], out / "fixed.csv")
    fields = {"typical": "typical", "light": "light", "mean": "y", "event": "x50_m"}
    rows = []
    for scope, role, section in views(batch, core):
        for target, col in fields.items():
            b = (
                section
                if target != "event"
                else section.merge(raw[["group", "x50_m"]], on="group")
            )
            rows.append(evaluate(b, names, col, scope, role, target))
    table = pd.concat(rows, ignore_index=True)
    csv(table, out / "metrics.csv")
    if not core:
        assert len(table) == 704
        rep = []
        for (suite, k), sec in batch[batch.role.eq("test")].groupby(
            ["suite", "repeat"]
        ):
            for target, col in fields.items():
                b = (
                    sec
                    if target != "event"
                    else sec.merge(raw[["group", "x50_m"]], on="group")
                )
                rep.append(
                    evaluate(b, names, col, suite, "test", target).assign(repeat=k)
                )
        reps = pd.concat(rep, ignore_index=True)
        csv(reps, out / "per_repeat.csv")
        comparisons = []
        for (scope, target), block in reps.groupby(["scope", "target"]):
            if block["repeat"].nunique() < 2:
                continue
            for field in ["rmse", "mae", "r2"]:
                arr = block.pivot(index="repeat", columns="method", values=field)
                for other in [
                    "pre_capmat",
                    "v2_material_raw",
                    "capmat",
                    "batch",
                    "guarded",
                    "lightorder",
                    "lightblend",
                ]:
                    gap = arr.lightmat - arr[other]
                    comparisons.append(
                        {
                            "scope": scope,
                            "target": target,
                            "metric": field,
                            "control": other,
                            "n": len(gap),
                            "wins": int(
                                (gap.gt(0) if field == "r2" else gap.lt(0)).sum()
                            ),
                            "mean_delta": gap.mean(),
                            "median_delta": gap.median(),
                        }
                    )
        csv(pd.DataFrame(comparisons), out / "wins.csv")
        test = table.merge(
            pd.read_csv(small / "metrics.csv"),
            on=["scope", "role", "method", "target"],
            validate="one_to_one",
        )
        assert len(test) == 16
        for col in ["rmse", "mae", "r2"]:
            np.testing.assert_allclose(
                test[col + "_x"], test[col + "_y"], rtol=0, atol=1.0e-12
            )
        write(
            out / "audit.json",
            {
                "protocol": PROTOCOL,
                "fit_count": len(keys),
                "heldout_light_bounds_checked": int(batch.role.eq("test").sum()),
                "max_shift": float((batch.light - batch.y).abs().max()),
                "core_rows": len(test),
                "sha_fixed": digest(MODELS / "fixed/lightmat.ubj"),
                "sha_full": digest(MODELS / "full/lightmat.ubj"),
            },
        )
    print(
        table[(table.target == "light") & (table.method == "lightmat")]
        .round(6)
        .to_string(index=False)
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--core", action="store_true")
    run(cli.parse_args().core)
