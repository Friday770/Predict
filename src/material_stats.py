"""Paired, descriptive uncertainty and failure modes of the material estimator.

All repetitions for one condition travel together in each resample. The OOF
estimates stay fixed. This does not reproduce sampling of a new site or the
preceding model selection, and is not a test of statistical significance.
"""

import numpy as np
import pandas as pd

from common import arrays, load, scores, write_json
from material_cache import DEST, plans

SEED = 20261223
DRAWS = 20000
MODELS = ["material", "free_grid", "continuous", "local", "equal", "xgb"]
SUITES = ["repeat", "fold3", "fold10", "near", "loo", "nested", "prefix", "unseen_e"]


def bootstrap(d, frame):
    truth = d.x50_m.to_numpy()
    rng = np.random.default_rng(SEED)
    weights = rng.multinomial(len(d), np.full(len(d), 1 / len(d)), size=DRAWS) / len(d)
    var = weights @ (truth**2) - (weights @ truth) ** 2
    assert np.all(var > 0)
    rows = []
    for suite in ("repeat", "fold10", "loo", "near"):
        part = frame.loc[frame.suite == suite].sort_values(["repeat", "group"])
        assert np.array_equal(part.group.unique(), d.group)
        stacked = part[MODELS].to_numpy().reshape(-1, len(d), len(MODELS))
        err = stacked - truth[None, :, None]
        mse = (err**2).mean(axis=0)
        ae = np.abs(err).mean(axis=0)
        mse_rep = weights @ mse
        for metric, point, draws in [
            ("rmse", np.sqrt(mse.mean(0)), np.sqrt(mse_rep)),
            ("mae", ae.mean(0), weights @ ae),
            ("r2", 1.0 - mse.mean(0) / np.var(truth), 1.0 - mse_rep / var[:, None]),
        ]:
            for i, name in enumerate(MODELS[1:], 1):
                diff = draws[:, 0] - draws[:, i]
                lo, hi = np.quantile(diff, [0.025, 0.975])
                rows.append(
                    {
                        "suite": suite,
                        "model": MODELS[0],
                        "reference": name,
                        "metric": metric,
                        "delta": point[0] - point[i],
                        "lower": lo,
                        "upper": hi,
                        "fraction_better": np.mean(
                            diff > 0 if metric == "r2" else diff < 0
                        ),
                    }
                )
    return pd.DataFrame(rows)


def details(d, frame):
    p = frame[frame.suite == "repeat"].copy()
    x = arrays(d)[0]
    support = np.zeros((len(plans(d)), len(d)), int)
    for i, (suite, _, _, t, v) in enumerate(plans(d)):
        if suite == "repeat":
            support[i, v] = (x[t, 5:] == x[v, None, 5:]).all(2).sum(1)
    p["support"] = support[p.split_id, p.group]
    p["err"] = p.material - p.x50_m
    p["ae"] = p.err.abs()
    p["se"] = p.err.pow(2)
    p["ok"] = p.ae <= 0.05
    grouped = p.groupby("group")
    overview = grouped.agg(
        members=("members", "first"),
        source=("source", "first"),
        n=("n", "first"),
        x50_m=("x50_m", "first"),
        prediction_mean=("material", "mean"),
        prediction_min=("material", "min"),
        prediction_max=("material", "max"),
        mae=("ae", "mean"),
        mse=("se", "mean"),
        bias_m=("err", "mean"),
        within_5cm=("ok", "mean"),
        mean_support=("support", "mean"),
    ).reset_index()
    overview["share"] = overview.mse / overview.mse.sum()
    overview["rmse"] = np.sqrt(overview.pop("mse"))
    overview = overview.sort_values("share", ascending=False)
    grouped_by = {
        "target": pd.cut(
            p.x50_m,
            [0, 0.2, 0.4, 0.7, np.inf],
            labels=["0-0.2", "0.2-0.4", "0.4-0.7", "above_0.7"],
        ),
        "matched": np.where(p.support > 0, "yes", "no"),
        "repeat_count": np.where(p.n > 1, "multiple", "single"),
        "prefix": p.source,
    }
    rows = []
    for kind, values in grouped_by.items():
        for tag, g in p.groupby(values, observed=True):
            for name in MODELS:
                er = g[name] - g.x50_m
                rows.append(
                    dict(
                        group_by=kind,
                        category=tag,
                        model=name,
                        conditions=g.group.nunique(),
                        n=len(g),
                        **scores(g.x50_m, g[name]),
                        bias_m=er.mean(),
                        within_5cm=(er.abs() <= 0.05).mean(),
                    )
                )
    return overview, pd.DataFrame(rows)


def main():
    d = load(False)
    frame = pd.read_csv(DEST / "predictions.csv")
    assert set(frame.suite) == set(SUITES)
    paired = bootstrap(d, frame)
    errors, bands = details(d, frame)
    reps = []
    for (suite, r), part in frame.groupby(["suite", "repeat"]):
        assert len(part) == len(d) and part.group.nunique() == len(d)
        for name in MODELS:
            e = part[name] - part.x50_m
            reps.append(
                dict(
                    suite=suite,
                    repeat=r,
                    model=name,
                    **scores(part.x50_m, part[name]),
                    within_5cm=(e.abs() <= 0.05).mean(),
                    bias_m=e.mean(),
                )
            )
    rep = pd.DataFrame(reps)
    for file, df in [
        ("paired", paired),
        ("conditions", errors),
        ("subsets", bands),
        ("by_repeat", rep),
    ]:
        df.to_csv(DEST / (file + ".csv"), index=False)
    write_json(
        DEST / "resampling.json",
        {
            "unit": "condition",
            "draws": DRAWS,
            "seed": SEED,
            "delta": "material minus reference",
            "note": "同一工况各轮预测一起重采样。固定已得到的折外预测，未重新拟合或模拟矿山抽样。",
        },
    )
    print(paired.query('suite=="repeat"').round(6).to_string(index=False))
    print(
        bands.query('model=="material" and group_by!="prefix"')
        .round(6)
        .to_string(index=False)
    )
    print(errors.head(5).round(5).to_string(index=False))
    print(rep.query('suite=="repeat" and model=="material"').describe().round(5))


if __name__ == "__main__":
    main()
