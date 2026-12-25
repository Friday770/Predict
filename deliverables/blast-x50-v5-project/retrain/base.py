"""Shared data, reproducible partitions, scores and process-local settings."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, LeaveOneGroupOut

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RESULTS = HERE / "results"
MODELS = HERE / "models"
DATA = HERE / "processed"
FIELDS = ["s_b", "h_b", "b_d", "t_b", "pf", "x_b", "e_gpa"]
RAW = ROOT / "blast.csv"
HASH = "b8570daa0fe916cceb32fa1adba7e905bba511b5d048609e70e8de73a037c4fd"


def read():
    if hashlib.sha256(RAW.read_bytes()).hexdigest() != HASH:
        raise ValueError("原始文件已变化，请使用本轮数据对应的版本。")
    raw = pd.read_csv(RAW)
    assert (
        len(raw) == 110
        and raw.sample_id.is_unique
        and (raw[FIELDS + ["x50_m"]] > 0).all().all()
    )
    by = raw.groupby(FIELDS, sort=False)
    raw["group"] = by.ngroup()
    tab = by.agg(
        n=("x50_m", "size"),
        y=("x50_m", "mean"),
        median=("x50_m", "median"),
        minimum=("x50_m", "min"),
        maximum=("x50_m", "max"),
        members=("sample_id", "|".join),
        observations=("x50_m", lambda x: "|".join(f"{q:.2f}" for q in x)),
    ).reset_index()
    tab["group"] = np.arange(len(tab))
    assert len(tab) == 98 and tab.n.sum() == 110
    old = pd.read_csv(ROOT / "data" / "groups.csv")
    np.testing.assert_array_equal(tab[FIELDS], old[FIELDS])
    np.testing.assert_allclose(tab.y, old.x50_m, rtol=0, atol=1.0e-14)
    for name in ["cluster", "split", "source"]:
        tab[name] = old[name]
    return raw, tab


def arr(d):
    return (
        d[FIELDS].to_numpy(float),
        d.y.to_numpy(float),
        d.n.to_numpy(float),
        d["median"].to_numpy(float),
    )


def balanced(e, folds, seed):
    # Class sizes can be smaller than folds. Cycle offsets across classes.
    rng = np.random.default_rng(seed)
    labels = np.empty(len(e), int)
    start = 0
    for level in rng.permutation(np.unique(e)):
        ids = rng.permutation(np.flatnonzero(e == level))
        labels[ids] = (np.arange(len(ids)) + start) % folds
        start = (start + len(ids)) % folds
    for j in range(folds):
        yield np.flatnonzero(labels != j), np.flatnonzero(labels == j)


def plans(d):
    jobs = []
    for name, nf in [("five", 5), ("ten", 10), ("three_e", 3), ("two_e", 2)]:
        for r in range(20):
            parts = (
                balanced(d.e_gpa.to_numpy(), nf, 240901 + r)
                if name.endswith("_e")
                else KFold(nf, shuffle=True, random_state=612071 + r).split(d)
            )
            for j, (t, v) in enumerate(parts):
                jobs.append((name, r, j, t, v))
    pairs = pd.read_csv(ROOT / "data" / "near_pairs.csv")
    groups = d.group.to_numpy().copy()
    for a, b in zip(pairs.a_group, pairs.b_group):
        groups[groups == groups[b]] = groups[a]
    assert len(np.unique(groups)) == 84
    for r in range(5):
        for j, (_, g) in enumerate(
            KFold(5, shuffle=True, random_state=43921 + r).split(np.unique(groups))
        ):
            selected = np.isin(groups, np.unique(groups)[g])
            jobs.append(
                ("near", r, j, np.flatnonzero(~selected), np.flatnonzero(selected))
            )
    for name, col in [("unseen_e", "e_gpa"), ("prefix", "source")]:
        for j, (t, v) in enumerate(LeaveOneGroupOut().split(d, groups=d[col])):
            jobs.append((name, 0, j, t, v))
    test = d.split.to_numpy() == "test"
    jobs.append(("replay", 0, 0, np.flatnonzero(~test), np.flatnonzero(test)))
    jobs.append(("full", 0, 0, np.arange(len(d)), np.array([], int)))
    return jobs


def scores(y, p):
    y = np.asarray(y)
    p = np.asarray(p)
    sse = ((p - y) ** 2).mean()
    return {
        "rmse": float(np.sqrt(sse)),
        "mae": float(abs(p - y).mean()),
        "r2": float(1 - sse / y.var()) if y.var() > 1e-15 else None,
        "bias_m": float((p - y).mean()),
        "within_5cm": float((abs(p - y) <= 0.05).mean()),
    }


def write(path, thing):
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(
            thing,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
            default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x),
        )
        + "\n"
    )
    tmp.replace(path)


def csv(frame, path):
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    opts = {"method": "gzip", "mtime": 0} if path.suffix == ".gz" else None
    temp = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temp, index=False, encoding="utf-8-sig", compression=opts)
    temp.replace(path)
