"""Evaluate each random seed separately, then average its test metrics (no best seed)."""

import argparse

import numpy as np
import pandas as pd

from poa_typical.base import SEED, csv, data, typical

from .common import OLD, tasks
from .optimizer import BUDGETS, DEST, METHODS, MODELS, SEEDS
from .score_interval import SCORES


def load_fold(key, model):
    t, v = tasks()[key]
    root = DEST / model / key
    w = pd.read_csv(root / "selected.csv.gz")
    assert len(w) == len(SEEDS) * len(METHODS) * len(BUDGETS)
    assert (w.task == key).all() and (w.model == model).all()
    assert not w.duplicated(["seed", "method", "budget"]).any()
    assert w[w.budget == 12].groupby("seed").code.nunique().eq(1).all()
    assert (
        w.groupby(["seed", "method"])
        .loss.apply(lambda s: s.is_monotonic_decreasing)
        .all()
    )
    assert w.grid_code.nunique() == 1
    exact = {
        "task": key,
        "model": model,
        "seed": -1,
        "method": "grid",
        "budget": 8192,
        "step": 8192,
        "code": w.grid_code.iloc[0],
        "loss": w.best_grid.iloc[0],
        "best_grid": w.best_grid.iloc[0],
        "grid_code": w.grid_code.iloc[0],
        "gap_mm": 0.0,
        "optimal": True,
    }
    w = pd.concat([w, pd.DataFrame([exact])], ignore_index=True)
    out = pd.read_csv(root / "outer.csv.gz").set_index("group")
    np.testing.assert_array_equal(out.index[out.role == "test"], v)
    np.testing.assert_array_equal(out.index[out.role == "train"], t)
    d = out.loc[v, w.code.astype(str)].to_numpy().T
    assert d.shape == (len(w), len(v))
    rep = 0 if key == "fixed" else int(key.split("_")[1])
    forecasts = pd.DataFrame(
        {
            "task": key,
            "model": model,
            "group": np.tile(v, len(w)),
            "repeat": rep,
            "seed": np.repeat(w.seed.to_numpy(), len(v)),
            "method": np.repeat(w.method.to_numpy(), len(v)),
            "budget": np.repeat(w.budget.to_numpy(), len(v)),
            "code": np.repeat(w.code.to_numpy(), len(v)),
            "typical": np.tile(typical(v), len(w)),
            "prediction": d.ravel(),
        }
    )
    return w, forecasts


def tabulate(keys, scope):
    pairs = [load_fold(k, m) for k in keys for m in MODELS]
    win = pd.concat([w for w, f in pairs], ignore_index=True)
    predictions = pd.concat([f for w, f in pairs], ignore_index=True)
    metrics = []
    keycols = ["model", "method", "budget", "seed"]
    assert not predictions.duplicated([*keycols, "task", "group"]).any()
    events = predictions.merge(
        data()[0][["group", "x50_m"]], on="group", validate="many_to_many"
    )
    for target, frame, field in [
        ("typical", predictions, "typical"),
        ("event", events, "x50_m"),
    ]:
        err = frame.prediction - frame[field]
        checks = frame.assign(sq=err**2, absolute=abs(err), yy=frame[field] ** 2)
        stats = (
            checks.groupby(keycols)
            .agg(
                N=("group", "size"),
                mse=("sq", "mean"),
                mae=("absolute", "mean"),
                avg=(field, "mean"),
                avg2=("yy", "mean"),
            )
            .reset_index()
        )
        stats["rmse"] = np.sqrt(stats.mse)
        stats["r2"] = 1 - stats.mse / (stats.avg2 - stats.avg**2)
        assert stats.N.eq(
            (20 if target == "typical" else 21)
            if scope == "fixed"
            else (294 if target == "typical" else 330)
        ).all()
        metrics.append(stats.drop(columns=["avg", "avg2", "mse"]).assign(target=target))
    seeds = pd.concat(metrics, ignore_index=True)
    keys3 = ["model", "method", "budget"]
    gap = (
        win.assign(within_half=win.gap_mm <= 0.5)
        .groupby(keys3)
        .agg(
            searches=("code", "size"),
            optimal_rate=("optimal", "mean"),
            gap_mm=("gap_mm", "mean"),
            within_half=("within_half", "mean"),
            median_gap_mm=("gap_mm", "median"),
            inner_rmse=("loss", "mean"),
            avg_best_step=("step", "mean"),
        )
        .reset_index()
    )
    s = (
        seeds.groupby(keys3 + ["target"])
        .agg(
            seeds=("seed", "size"),
            N=("N", "first"),
            rmse=("rmse", "mean"),
            sd_rmse=("rmse", "std"),
            mae=("mae", "mean"),
            r2=("r2", "mean"),
            min_rmse=("rmse", "min"),
            max_rmse=("rmse", "max"),
        )
        .reset_index()
    )
    summary = s.merge(gap, on=keys3, validate="many_to_one")
    # Verify standard-seed POA reproduces both the single tree and the released batch predictor.
    old = pd.read_csv(SCORES / "first_point_metrics.csv")
    for m in MODELS:
        for target in ["typical", "event"]:
            row = seeds[
                (seeds.method == "POA")
                & (seeds.model == m)
                & (seeds.budget == 240)
                & (seeds.seed == SEED)
                & (seeds.target == target)
            ]
            ref = old[
                (old.role == "test")
                & (old.target == target)
                & (old.scope == scope)
                & (old.method == m)
            ]
            for f in ("rmse", "mae", "r2"):
                np.testing.assert_allclose(row[f], ref[f], rtol=0, atol=2e-12)
    return [d.assign(scope=scope) for d in [win, predictions, seeds, summary]]


def run(fixed):
    cases = [(("fixed",), "fixed")]
    if not fixed:
        cases.append((OLD[:15], "cv3"))
    all_tables = [tabulate(k, scope) for k, scope in cases]
    for name, group in zip(
        ["winners.csv", "predictions.csv.gz", "seed_metrics.csv", "metrics.csv"],
        zip(*all_tables, strict=True),
        strict=True,
    ):
        d = pd.concat(group, ignore_index=True)
        csv(d, SCORES / (("fixed_" if fixed else "") + "optimizer_" + name))
    print(
        d[(d.scope == cases[-1][1]) & (d.budget >= 240) & (d.target == "typical")][
            [
                "model",
                "method",
                "seeds",
                "searches",
                "optimal_rate",
                "gap_mm",
                "rmse",
                "mae",
                "r2",
            ]
        ]
        .round(6)
        .to_string(index=False)
    )


if __name__ == "__main__":
    pa = argparse.ArgumentParser()
    pa.add_argument("--fixed-only", action="store_true")
    run(pa.parse_args().fixed_only)
