"""Shared utilities. Predictors only receive numeric fields; rows are condition groups."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from prepare import DATA, FIELDS, ROOT, TARGET

RES = ROOT / "results"
MODELS = ROOT / "models"
DEV_REPS = 4


def load(dev=True):
    return pd.read_csv(DATA / ("development.csv" if dev else "groups.csv"))


def arrays(df):
    return df[FIELDS].to_numpy(dtype=float), df[TARGET].to_numpy(dtype=float)


def cv(n, repeats=DEV_REPS, seed=7103):
    return [
        (r, t, v)
        for r in range(repeats)
        for t, v in KFold(5, shuffle=True, random_state=seed + r).split(np.arange(n))
    ]


def features(x, view):
    s, h, b, t, p, u, e = x.T
    d = t * b
    physics = np.column_stack([s, h, d, p, u, e])
    if view == "raw":
        return x
    if view == "phys":
        return physics
    if view == "plus":
        return np.column_stack([x, d])
    if view == "geom":
        return np.column_stack([x, d, h * b, s * b, t / h, h / s])
    if view == "log":
        return np.log(x)
    if view == "lphys":
        return np.log(physics)
    if view == "reduced":
        return np.column_stack([h, d, p, u, e])
    if view == "rock":
        return np.column_stack([b, p, u, e])
    if view == "compact":
        return np.column_stack([s, h, b, t, p, u, e, d, u / p])
    if view == "lplus":
        return np.log(np.column_stack([x, d]))
    raise ValueError(view)


def scores(y, p):
    # Each repetition gets identical targets. RMSE here is pooled over all rows.
    er = np.asarray(p) - np.asarray(y)
    assert np.isfinite(er).all()
    mse = np.mean(er**2)
    return {
        "rmse": float(np.sqrt(mse)),
        "mae": float(np.abs(er).mean()),
        "r2": float(1 - mse / np.var(y)) if np.var(y) > 1e-15 else None,
    }


def criterion(y, p):
    s = scores(y, p)
    return 0.8 * s["rmse"] + 0.2 * s["mae"]


def write_json(path, obj):
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(
        json.dumps(
            obj,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
            default=lambda z: z.tolist() if hasattr(z, "tolist") else str(z),
        )
        + "\n"
    )
    tmp.replace(path)


def report_cv(out, y, ps, params=None):
    out.mkdir(exist_ok=True, parents=True)
    res = []
    for name, p in ps.items():
        res.append({"name": name, **scores(y, p), "criterion": criterion(y, p)})
    tab = pd.DataFrame(res).sort_values("criterion")
    tab.to_csv(out / "metrics.csv", index=False)
    np.savez_compressed(out / "predictions.npz", **ps)
    if params is not None:
        write_json(out / "params.json", params)
    return tab
