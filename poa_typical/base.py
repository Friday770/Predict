"""Split by complete input groups before constructing any regression targets."""

from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, LeaveOneGroupOut

from retrain.base import FIELDS, HASH, arr, balanced, csv, read, write
from retrain.consensus import labels
from src.prepare import holdout

DIR = Path(__file__).resolve().parent
OUT = DIR / "results"
MODELS = DIR / "models"
LOG = DIR / "logs"
SEED = 20260
INNER = (8040, 8041, 8042)
MAIN = "poa"
VARS = ("s_b", "h_b", "t_d", "pf", "x_b", "e_gpa")


@lru_cache(maxsize=1)
def data():
    raw, d = read()
    x, y, n, _ = arr(d)
    d["t_d"] = d.t_b * d.b_d
    cluster, test = holdout(d)
    np.testing.assert_array_equal(d.cluster, cluster)
    np.testing.assert_array_equal(d.split.eq("test"), test)
    assert d.group.is_unique and not d.duplicated(list(VARS)).any()
    assert raw.groupby("group").x50_m.size().sum() == 110
    return raw, d, x, y, n


def transform(x, view="poa"):
    if view == "seven":
        return x.copy()
    ans = x[:, [0, 1, 3, 4, 5, 6]].copy()
    if view != "nobd":
        ans[:, 2] *= x[:, 2]
    return ans


@lru_cache(maxsize=1)
def nearby():
    from scipy.sparse.csgraph import connected_components

    x = data()[2]
    ratio = x[:, None, :] / x[None, :, :]
    edges = np.maximum(ratio, 1.0 / ratio).max(2) <= 1.05 + 1.0e-12
    n, groups = connected_components(edges, directed=False)
    assert n == 84 and np.triu(edges, 1).sum() == 14
    return groups


def partitions(ids, seed, near=False):
    labels = nearby()[ids] if near else ids
    groups = np.unique(labels) if near else labels
    for k, (a, b) in enumerate(KFold(5, shuffle=True, random_state=seed).split(groups)):
        if near:
            take = np.isin(labels, groups[b])
            assert not np.intersect1d(labels[take], labels[~take]).size
            yield k, ids[~take], ids[take]
        else:
            yield k, ids[a], ids[b]


def parts(suite):
    _, d, x, _y, _n = data()
    ids = np.arange(len(d))
    if suite == "fixed":
        v = d.split.eq("test").to_numpy()
        yield "fixed", ids[~v], ids[v]
    elif suite == "full":
        yield "full", ids, ids[:0]
    elif suite in ("cv", "cv_more", "balanced"):
        for r in (
            range(3)
            if suite == "cv"
            else range(3, 20)
            if suite == "cv_more"
            else range(20)
        ):
            if suite == "balanced":
                folds = balanced(x[:, 6], 3, 240901 + r)
            else:
                folds = KFold(5, shuffle=True, random_state=612071 + r).split(d)
            for k, (t, v) in enumerate(folds):
                yield f"{'balanced' if suite == 'balanced' else 'cv'}_{r:02}_{k}", t, v
    elif suite == "near":
        for r in range(5):
            for k, t, v in partitions(ids, 43921 + r, True):
                yield f"near_{r:02}_{k}", t, v
    elif suite in ("source", "elastic"):
        g = d.source if suite == "source" else d.e_gpa
        for k, (t, v) in enumerate(LeaveOneGroupOut().split(d, groups=g)):
            yield f"{suite}_{k:02}", t, v
    else:
        raise ValueError(suite)


SUITES = ("fixed", "full", "cv", "balanced", "source", "elastic", "cv_more", "near")


@lru_cache(maxsize=1)
def index():
    return {key: (t, v) for s in SUITES for key, t, v in parts(s)}


def group(key):
    if key.startswith("cv_") and int(key.split("_")[1]) >= 3:
        return "cv_more"
    return key.split("_")[0]


def inner(t, near=False):
    # Input indices are absolute IDs, one for each distinct condition.
    for r, seed in enumerate(INNER):
        for k, a, b in partitions(t, seed, near):
            yield r, k, a, b


def typical(ids):
    _, _, x, y, n = data()
    return (
        labels(x[ids], y[ids], n[ids])[0]["consensus"]
        if len(ids)
        else np.array([], float)
    )


def sample(ids, kind="poa"):
    """Pass only the designated subset, including when calculating the derived reference."""
    raw, _d, _x, y, _n = data()
    if kind == "events":
        b = raw[raw.group.isin(ids)]
        return b.group.to_numpy(), b.x50_m.to_numpy(float)
    if kind == "means":
        return ids, y[ids].copy()
    a = typical(ids)
    if kind == "mixed":
        return ids, 0.70 * a + 0.30 * y[ids]
    return ids, a


def ytrain(ids, kind):
    return sample(ids, kind)


def yval(ids, kind):
    return sample(ids, "poa" if kind == "mixed" else kind)


def metrics(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    assert y.shape == p.shape and y.size and np.isfinite(y + p).all()
    err = p - y
    mse = float((err**2).mean())
    return {
        "N": len(y),
        "rmse": np.sqrt(mse),
        "mae": abs(err).mean(),
        "r2": 1 - mse / y.var() if y.var() > 1e-18 else None,
        "mse": mse,
        "bias": err.mean(),
        "within20": (abs(err) <= 0.20 * y).mean(),
        "worst": abs(err).max(),
    }


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def config(path):
    return json.loads(path.read_text())


def plan():
    raw, d, _x, y, _n = data()
    OUT.mkdir(exist_ok=True)
    MODELS.mkdir(exist_ok=True)
    LOG.mkdir(exist_ok=True)
    frames = []
    for key, (t, v) in index().items():
        assert not np.intersect1d(t, v).size
        np.testing.assert_array_equal(np.sort(np.r_[t, v]), d.group)
        for role, ids in [("train", t), ("test", v)]:
            if not len(ids):
                continue
            z = d.iloc[ids][["group", "members", "source", "e_gpa", "n", "y"]].copy()
            z["typical"] = typical(ids)
            z["delta_m"] = z.typical - z.y
            z["batch_E"] = z.groupby("e_gpa").y.transform("size")
            frames.append(z.assign(task=key, role=role))
    f = pd.concat(frames, ignore_index=True)
    csv(f, OUT / "outer_targets.csv.gz")
    sub = f[f.task == "fixed"].set_index("group")
    q = d.copy()
    q["near_component"] = nearby()
    q["fixed_typical"] = sub.typical
    q["fixed_delta_m"] = sub.delta_m
    q["fixed_batch_E"] = sub.batch_E
    q["full_typical"] = typical(np.arange(len(y)))
    q["full_delta_m"] = q.full_typical - y
    csv(q, OUT / "conditions.csv")
    csv(
        raw.merge(
            q[
                [
                    "group",
                    "members",
                    "split",
                    "cluster",
                    "n",
                    "y",
                    "fixed_typical",
                    "full_typical",
                ]
            ],
            on="group",
            validate="many_to_one",
        ),
        OUT / "observations.csv",
    )
    rows = []
    for key in index():
        for r, k, t, v in inner(index()[key][0], near=group(key) == "near"):
            assert not np.intersect1d(t, v).size
            for role, ids in [("train", t), ("valid", v)]:
                rows.append(
                    pd.DataFrame(
                        {
                            "task": key,
                            "repeat": r,
                            "fold": k,
                            "role": role,
                            "group": ids,
                            "mean_m": y[ids],
                            "typical_m": typical(ids),
                        }
                    )
                )
    csv(pd.concat(rows, ignore_index=True), OUT / "inner_targets.csv.gz")
    print(
        q.groupby("split")[["n", "y", "fixed_typical", "fixed_delta_m"]].agg(
            ["size", "mean", "std", "min", "max"]
        )
    )
    print(
        "Split maps and independent references written:", len(index()), "training tasks"
    )
    write(
        OUT / "protocol.json",
        {
            "raw_sha256": HASH,
            "design_sha256": digest(DIR / "方案.md"),
            "n_raw": len(raw),
            "n_groups": len(q),
            "test_groups": index()["fixed"][1],
            "seed": SEED,
            "inner_seeds": INNER,
            "features": VARS,
            "columns": FIELDS,
        },
    )


if __name__ == "__main__":
    plan()
