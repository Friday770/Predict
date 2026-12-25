"""Additional checks behind Tables 3-6 and the probability and direction analyses."""

from argparse import ArgumentParser

import numpy as np
import pandas as pd

from poa_typical.base import config, csv, data, typical
from poa_typical.distribution import HI, LEVELS, LO, QCOLS, cdf, crps, wis

from .common import OUT, V3, V4, interval_path, tasks
from .display import DIST
from .score_interval import SCOPE, SCORES


def fixed_inner():
    allrows = []
    for form, direct, rq in [
        ("typical", "direct", "rq"),
        ("event", "direct_events", "actual"),
    ]:
        folders = {
            "direct": interval_path("fixed", direct),
            "direct_cal": OUT / "interval" / (direct + "_cal") / "fixed",
            "rq": V3 / "interval" / rq / "fixed",
            "batch": interval_path("fixed", form),
        }
        prior = None
        for name, folder in folders.items():
            f = pd.read_csv(folder / "inner.csv.gz")
            keys = ["repeat", "fold", "group", "reference"]
            if prior is not None:
                np.testing.assert_allclose(prior, f[keys], atol=1e-12, rtol=0)
            prior = f[keys]
            q = f[QCOLS].to_numpy()
            y = f.reference.to_numpy()
            w = wis(y, q).mean()
            spec = config(folder / "best.json")
            assert abs(w - spec["inner_wis"]) < 1e-12
            item = {
                "method": name,
                "target": form,
                "N": len(f),
                "wis": w,
                "crps": crps(y, q).mean(),
                "brier": np.square(1 - cdf(0.2, q) - (y > 0.2)).mean(),
            }
            for p, l, h in zip(LEVELS, LO, HI):
                item[f"picp{p}"] = np.mean((q[:, l] <= y) & (y <= q[:, h]))
                item[f"mpiw{p}"] = np.mean(q[:, h] - q[:, l])
            allrows.append({**item, **spec["parameters"]})
    csv(pd.DataFrame(allrows), SCORES / "interval_inner.csv")


def brier(prefix):
    d = pd.read_csv(SCORES / (prefix + "interval_cases.csv.gz"), keep_default_na=False)
    d = d[d.method.isin(DIST) & d.role.eq("test")].copy()
    raw = data()[0]
    base = []
    for k in d.task.unique():
        t, _ = tasks()[k]
        for form, y in [
            ("typical", typical(t)),
            ("event", raw.loc[raw.group.isin(t), "x50_m"].to_numpy()),
        ]:
            base.append({"task": k, "target": form, "baseline": (y > 0.2).mean()})
    d = d.merge(pd.DataFrame(base), on=["task", "target"], validate="many_to_one")
    d["observed"] = (d.ref > 0.2).astype(int)
    d["baseline_brier"] = (d.baseline - d.observed) ** 2
    np.testing.assert_allclose(d.brier, (d.prob - d.observed) ** 2, rtol=0, atol=1e-12)
    d["bin"] = np.minimum(np.floor(d.prob * 5), 4).astype(int)
    stats = []
    bins = []
    for scope, keys in SCOPE.items():
        z = d[d.task.isin(keys)]
        if z.task.nunique() != len(keys):
            continue
        a = (
            z.groupby(["method", "target"])
            .agg(
                N=("group", "size"),
                prob=("prob", "mean"),
                frequency=("observed", "mean"),
                brier=("brier", "mean"),
                baseline=("baseline_brier", "mean"),
            )
            .reset_index()
        )
        a["skill"] = 1 - a.brier / a.baseline
        b = (
            z.groupby(["method", "target", "bin"])
            .agg(
                N=("group", "size"),
                prob=("prob", "mean"),
                frequency=("observed", "mean"),
                brier=("brier", "mean"),
            )
            .reset_index()
        )
        b["lower"] = b.bin / 5
        b["upper"] = (b.bin + 1) / 5
        stats.append(a.assign(scope=scope))
        bins.append(b.assign(scope=scope))
    s = pd.concat(stats, ignore_index=True)
    csv(s, SCORES / (prefix + "exceedance.csv"))
    csv(pd.concat(bins, ignore_index=True), SCORES / (prefix + "reliability.csv"))
    print(
        s[s.scope.eq("all40" if not prefix else "cv3")].round(6).to_string(index=False)
    )


def repeat_wins(prefix):
    rows = []
    for group, metric in [("point", "rmse"), ("point", "mae"), ("interval", "wis")]:
        df = pd.read_csv(SCORES / (prefix + group + "_repeats.csv"))
        for (scope, target), s in df.groupby(["scope", "target"]):
            a = s.pivot(index="repeat", columns="method", values=metric)
            assert not a.isna().any().any()
            for m in a.columns:
                if m == "batch":
                    continue
                diff = a[m] - a.batch
                rows.append(
                    {
                        "category": group,
                        "scope": scope,
                        "target": target,
                        "metric": metric,
                        "control": m,
                        "N": len(a),
                        "batch_lower": int((diff > 1.0e-12).sum()),
                        "ties": int((diff.abs() <= 1.0e-12).sum()),
                        "control_lower": int((diff < -1.0e-12).sum()),
                        "mean_gain": diff.mean(),
                        "median_gain": diff.median(),
                        "min_gain": diff.min(),
                        "max_gain": diff.max(),
                    }
                )
    csv(pd.DataFrame(rows), SCORES / (prefix + "wins.csv"))


def shift(prefix):
    f = pd.read_csv(SCORES / (prefix + "point_cases.csv.gz"))
    rows = []
    for scope, keys in SCOPE.items():
        d = f[f.task.isin(keys) & f.role.eq("test")].copy()
        if d.task.nunique() != len(keys):
            continue
        d["adjustment"] = abs(d.typical - d.y)
        d["resid2"] = (d.batch - d.typical) ** 2
        d["old2"] = (d.poa - d.typical) ** 2
        by = (
            d.groupby(["group", "members", "source", "e_gpa", "y"])
            .agg(
                N=("group", "size"),
                adjustment=("adjustment", "mean"),
                max_move=("adjustment", "max"),
                typical=("typical", "mean"),
                estimate=("batch", "mean"),
                se=("resid2", "sum"),
                old_se=("old2", "sum"),
            )
            .reset_index()
        )
        by["fraction"] = by.se / by.se.sum()
        by["rmse"] = np.sqrt(by.se / by.N)
        by["poa_rmse"] = np.sqrt(by.old_se / by.N)
        rows.append(by.sort_values("se", ascending=False).assign(scope=scope))
    csv(pd.concat(rows, ignore_index=True), SCORES / (prefix + "influence.csv"))


def ice():
    prior = pd.read_csv(V3 / "full_ice_summary.csv")
    old = prior[prior.method.isin(["poa", "free"])][
        [
            "method",
            "input",
            "N",
            "points",
            "reversed",
            "over5mm",
            "max_reversal",
            "flat",
        ]
    ]
    now = pd.read_csv(V4 / "ice.csv")
    other = now[(now.stage == "full") & now.method.isin(["batch", "guarded", "mono"])][
        [
            "method",
            "field",
            "N",
            "knots",
            "reversed",
            "over_5mm",
            "max_violation_m",
            "flat",
        ]
    ]
    other.columns = old.columns
    csv(pd.concat([old, other], ignore_index=True), SCORES / "ice_full.csv")
    external = pd.read_csv(V4 / "review/metrics.csv")
    external = external[
        external.scope.isin(["near", "elastic", "source"])
        & (external.role == "test")
        & external.method.isin(
            ["poa", "batch", "capmat", "guarded", "equal", "joint_v2_material_raw"]
        )
    ]
    csv(external, SCORES / "transfer.csv")


def rf():
    alt = pd.read_csv(SCORES / "rf_rounding.csv")
    rows = []
    for scope, keys in SCOPE.items():
        a = alt[alt.task.isin(keys)]
        assert len(a) == (20 if scope == "fixed" else 98 * len(keys) // 5)
        e = a.original - a.alternative
        item = {
            "scope": scope,
            "N": len(a),
            "label_max": a.ref_max.max(),
            "max_change": abs(e).max(),
            "mean_change": abs(e).mean(),
            "changed": (abs(e) > 1.0e-12).sum(),
        }
        for m in ["original", "alternative"]:
            delta = a[m] - a.typical
            mse = (delta**2).mean()
            item.update(
                {
                    m + "_rmse": np.sqrt(mse),
                    m + "_mae": abs(delta).mean(),
                    m + "_r2": 1 - mse / a.typical.var(ddof=0),
                }
            )
        rows.append(item)
    csv(pd.DataFrame(rows), SCORES / "rf_sensitivity.csv")


if __name__ == "__main__":
    ap = ArgumentParser()
    ap.add_argument("--priority", action="store_true")
    prefix = "first_" if ap.parse_args().priority else ""
    fixed_inner()
    ice()
    repeat_wins(prefix)
    brier(prefix)
    shift(prefix)
    if not prefix:
        rf()
