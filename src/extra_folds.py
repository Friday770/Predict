"""Paired comparison with prior exploratory studies. No new held-out claim."""

import pandas as pd
from sklearn.model_selection import KFold, LeaveOneGroupOut

from common import DATA, RES, load, scores
from evaluate import splits

OUT = RES / "exploratory" / "iteration2"


def tasks(d):
    for r in range(20):
        for j, (a, b) in enumerate(
            KFold(5, shuffle=True, random_state=612071 + r).split(d)
        ):
            yield "repeat", r, j, a, b
    for name in ("near", "prefix", "nested", "loo"):
        for r, j, t, v in splits(d, name):
            yield name, r, j, t, v
    for j, (a, b) in enumerate(LeaveOneGroupOut().split(d, groups=d.e_gpa)):
        yield "unseen_e", 0, j, a, b


def paired(d, name, r, t, v):
    assert set(t).isdisjoint(v) and len(t) + len(v) == len(d)
    if name == "prefix":
        assert set(d.source.iloc[t]).isdisjoint(d.source.iloc[v])
    if name == "unseen_e":
        assert set(d.e_gpa.iloc[t]).isdisjoint(d.e_gpa.iloc[v])
    z = d.iloc[v][["group", "members", "n", "source", "x50_m"]].copy()
    z["suite"] = name
    z["repeat"] = r
    return z


def save_results(dest, data, names):
    dest.mkdir(parents=True, exist_ok=True)
    data = data.sort_values(["suite", "repeat", "group"]).reset_index(drop=True)
    assert not data.duplicated(["suite", "repeat", "group"]).any()
    assert data.groupby(["suite", "repeat"]).size().eq(98).all()
    assert data[data.suite == "repeat"]["repeat"].nunique() == 20
    raw = pd.read_csv(DATA / "records.csv")[["group", "x50_m"]]
    events = data.drop(columns=["x50_m"]).merge(raw, on="group")
    rows = []
    for unit, frame in [("condition", data), ("event", events)]:
        for suite, part in frame.groupby("suite"):
            for key in names:
                s = scores(part.x50_m.to_numpy(), part[key].to_numpy())
                rows.append(
                    {"unit": unit, "suite": suite, "model": key, "n": len(part), **s}
                )
    df = pd.DataFrame(rows)
    df.to_csv(dest / "metrics.csv", index=False)
    data.to_csv(dest / "predictions.csv", index=False)
    print(
        df[(df.unit == "condition") & (df.suite == "repeat")]
        .sort_values("rmse")
        .round(6)
        .to_string(index=False)
    )
    return df


def reference():
    """Only read *after* generating predictions. Compare like-for-like models."""
    base = RES / "exploratory"
    size = pd.read_csv(base / "size" / "predictions.csv").query("folds == 5").copy()
    size["suite"] = "repeat"
    first = [size]
    for k in ["nested", "near", "prefix", "loo"]:
        a = pd.read_csv(RES / "evaluation" / k / "predictions.csv")
        a["suite"] = k
        a["local"] = a.predicted_m
        a["xgb"] = a.paper_m
        first.append(a)
    a = pd.read_csv(base / "calibration" / "unseen_e.csv")
    a["suite"] = "unseen_e"
    a["repeat"] = 0
    first.append(a)
    cols = ["suite", "repeat", "group", "x50_m", "local", "xgb"]
    return (
        pd.concat([f[cols] for f in first]).sort_values(cols[:3]).reset_index(drop=True)
    )


if __name__ == "__main__":
    d = load(False)
    print("Tasks", len(list(tasks(d))))
    print(reference().groupby("suite").size())
