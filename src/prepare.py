"""Audit the exact input groups and lock a split using only covariates."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from sklearn.model_selection import KFold

FIELDS = ["s_b", "h_b", "b_d", "t_b", "pf", "x_b", "e_gpa"]
TARGET = "x50_m"
ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RAW = ROOT / "blast.csv"
HASH = "b8570daa0fe916cceb32fa1adba7e905bba511b5d048609e70e8de73a037c4fd"


def holdout(d):
    x = d[["s_b", "h_b", "t_d", "pf", "x_b", "e_gpa"]].to_numpy()
    z = (x - x.mean(0)) / x.std(0)
    lab = fcluster(linkage(z, method="ward"), t=9, criterion="maxclust")
    sizes = np.bincount(lab)[1:]
    ideal = sizes * 20 / len(d)
    count = np.maximum(1, np.floor(ideal).astype(int))
    while count.sum() < 20:
        count[np.argmax(ideal - count)] += 1
    assert count.sum() == 20 and (count < sizes).all()
    rng = np.random.default_rng(42)
    test = np.zeros(len(x), dtype=bool)
    for c, n in enumerate(count, 1):
        test[rng.choice(np.where(lab == c)[0], n, replace=False)] = True
    return lab, test


def audit():
    assert hashlib.sha256(RAW.read_bytes()).hexdigest() == HASH
    d = pd.read_csv(RAW, encoding="utf-8-sig")
    assert (
        list(d.columns) == ["sample_id"] + FIELDS + [TARGET] and d.sample_id.is_unique
    )
    assert len(d) == 110 and np.isfinite(d[FIELDS + [TARGET]]).all().all()
    assert (d[FIELDS + [TARGET]] > 0).all().all()
    d["source"] = d.sample_id.str.extract(r"^([A-Za-z]+)\d+$")[0]
    assert d.source.notna().all()
    g = d.groupby(FIELDS, sort=False)
    assert (g["source"].nunique() == 1).all()
    d["group"] = g.ngroup()
    a = g.agg(
        source=("source", "first"),
        n=(TARGET, "size"),
        x50_m=(TARGET, "mean"),
        median=(TARGET, "median"),
        lower=(TARGET, "min"),
        upper=(TARGET, "max"),
        members=("sample_id", lambda t: "|".join(t)),
        observations=(TARGET, lambda t: "|".join(map(str, t))),
    ).reset_index()
    a["group"] = np.arange(len(a))
    a["t_d"] = a.t_b * a.b_d
    a["spread"] = a.upper - a.lower
    a["action"] = np.select(
        [a.n == 1, a.spread == 0], ["single", "same_value"], default="mean_different"
    )
    assert (
        len(a) == 98
        and not a.round(8).duplicated(["s_b", "h_b", "t_d", "pf", "x_b", "e_gpa"]).any()
    )
    a["cluster"], test = holdout(a)
    a["split"] = np.where(test, "test", "dev")
    for repeat in range(5):
        fold = np.full(len(a), -1)
        for k, (_, v) in enumerate(
            KFold(5, shuffle=True, random_state=42101 + repeat).split(a)
        ):
            fold[v] = k
        a[f"outer_{repeat}"] = fold
    d = d.join(
        a[["cluster", "split", "action", "x50_m"]].rename(
            columns={"x50_m": "group_mean"}
        ),
        on="group",
    )
    d["within_error"] = d.x50_m - d.group_mean
    assert d.groupby("group")["split"].nunique().max() == 1
    DATA.mkdir(exist_ok=True)
    for name, frame in [
        ("groups", a),
        ("records", d),
        ("duplicates", a[a.n > 1]),
        ("development", a[~test]),
        (
            "splits",
            a[
                ["group", "members", "source", "cluster", "split"]
                + [f"outer_{i}" for i in range(5)]
            ],
        ),
    ]:
        frame.to_csv(DATA / (name + ".csv"), index=False, float_format="%.12g")
    sse = float(d.within_error @ d.within_error)
    stats = {
        "raw_sha256": HASH,
        "split_sha256": hashlib.sha256((DATA / "splits.csv").read_bytes()).hexdigest(),
        "raw": len(d),
        "groups": len(a),
        "repeated": int((a.n > 1).sum()),
        "conflicts": int((a.spread > 0).sum()),
        "single": int((a.n == 1).sum()),
        "raw_test_count": int((d.split == "test").sum()),
        "max_spread": float(a.spread.max()),
        "same_input_min_rmse": (sse / len(d)) ** 0.5,
        "same_input_max_r2": 1 - sse / float(((d.x50_m - d.x50_m.mean()) ** 2).sum()),
        "n_sources": int(d.source.nunique()),
        "min_mae": float(np.abs(d.x50_m - d.group.map(a["median"])).mean()),
    }
    (DATA / "audit.json").write_text(json.dumps(stats, indent=2))
    print(stats)
    print(pd.crosstab(a.cluster, a.split))
    print(pd.crosstab(a.source, a.split))


if __name__ == "__main__":
    audit()
