"""How much of the replay difference came from label treatment, holding views fixed?"""

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from retrain.analysis import grouped_bootstrap
from retrain.base import RESULTS, arr, csv, read, scores, write
from retrain.offset import FAMILIES
from retrain.recheck import checks
from retrain.tpe import CONTROL, Model, process

DEST = RESULTS / "ablation"
VERSIONS = ["observed", "slope_lite", "bounded"]
AGG = ["original_views", "lite_views", "bounded_views", "xgb_mix"]


def refit(job):
    x, y, n, q = job
    a = {"observed": y, **process(x, y, n, False)}
    group = Model(x, a, n, q)
    return np.stack(
        [
            np.column_stack(
                [
                    group.predict(dict(family=family, label=version, **CONTROL))
                    for family in FAMILIES
                ]
            )
            for version in VERSIONS
        ],
        axis=1,
    )


def run(workers):
    DEST.mkdir(exist_ok=True, parents=True)
    raw, d = read()
    x, y, n, _ = arr(d)
    splits = list(checks(d))
    tasks = [(x[t], y[t], n[t], x[v]) for *_, t, v in splits]
    with ProcessPoolExecutor(workers) as pool:
        results = list(pool.map(refit, tasks))
    pred = np.concatenate(results)
    np.savez_compressed(
        DEST / "views.npz", pred=pred, labels=VERSIONS, methods=FAMILIES
    )
    f = pd.read_csv(RESULTS / "recheck" / "predictions.csv.gz")
    np.testing.assert_array_equal(f.group, np.concatenate([z[-1] for z in splits]))
    np.testing.assert_allclose(
        f.old_xgb.clip(lower=0), pred[:, 0, 0], atol=1.0e-11, rtol=0
    )
    np.testing.assert_allclose(
        f.bounded_xgb.clip(lower=0), pred[:, 2, 0], atol=1.0e-11, rtol=0
    )
    z = f[
        [
            "group",
            "members",
            "suite",
            "repeat",
            "fold",
            "observed",
            "old_xgb",
            "bounded_xgb",
            "point",
            "lite",
        ]
    ].copy()
    z[AGG[:3]] = pred.mean(-1)
    z["xgb_mix"] = (z.lite_views + z.bounded_views) / 2
    ref = pd.read_csv(RESULTS / "tpe" / "predictions.csv.gz")
    a = ref[ref.target == "observed"]
    np.testing.assert_allclose(
        z.xgb_mix.to_numpy()[: len(a)], a.start, atol=1.0e-11, rtol=0
    )
    csv(z, DEST / "predictions.csv.gz")
    replay = pd.read_csv(RESULTS / "review" / "replay_20.csv")
    cols = ["original_views", "lite_views", "bounded_views", "xgb_mix", "tpe_xgb"]
    part = z[z.suite == "replay"].copy()
    part["tpe_xgb"] = a[a.suite == "replay"].top8.to_numpy()
    np.testing.assert_array_equal(replay.group, part.group)
    replay[cols] = part[cols].values
    replay["xgb_mix_error_m"] = replay.xgb_mix - replay.observed
    replay["abs_gain_vs_original_views_m"] = (
        replay.original_views - replay.observed
    ).abs() - replay.xgb_mix_error_m.abs()
    csv(replay, DEST / "replay_20.csv")
    table = []
    paired = []
    for name, g in z.groupby("suite"):
        if name == "resampling":
            continue
        events = g.merge(raw[["group", "x50_m"]], on="group")
        for key in [*AGG, "old_xgb", "bounded_xgb", "point", "lite"]:
            for entry, h, val in [
                ("observed", g, "observed"),
                ("event", events, "x50_m"),
            ]:
                table.append(
                    dict(
                        suite=name,
                        reference=entry,
                        model=key,
                        n=len(h),
                        **scores(h[val], h[key]),
                    )
                )
        if name in ["five", "ten", "replay"]:
            for k in ["original_views", "bounded_xgb", "old_xgb", "point"]:
                paired.extend(
                    [{"suite": name, **m} for m in grouped_bootstrap(k, "xgb_mix", g)]
                )
    r = z[z.suite == "resampling"]
    rs = pd.DataFrame(
        [
            dict(seed=seed, model=key, **scores(g.observed, g[key]))
            for seed, g in r.groupby("repeat")
            for key in [*AGG, "old_xgb", "bounded_xgb", "point", "lite"]
        ]
    )
    csv(rs, DEST / "scores_200.csv")
    csv(pd.DataFrame(paired), DEST / "paired.csv")
    stats = pd.DataFrame(table)
    csv(stats, DEST / "metrics.csv")
    data = rs.pivot(index="seed", columns="model", values="rmse")
    tabs = []
    for name, g in rs.groupby("model"):
        for key in ["rmse", "mae", "r2"]:
            rr = stats[
                (stats.suite == "replay")
                & (stats.model == name)
                & (stats.reference == "observed")
            ][key].iloc[0]
            tabs.append(
                {
                    "model": name,
                    "metric": key,
                    "mean": g[key].mean(),
                    "median": g[key].median(),
                    "sd": g[key].std(),
                    "p10": g[key].quantile(0.10),
                    "p90": g[key].quantile(0.90),
                    "replay": rr,
                    "at_or_better": int(
                        (g[key] >= rr if key == "r2" else g[key] <= rr).sum()
                    ),
                }
            )
    agg = pd.DataFrame(tabs)
    csv(agg, DEST / "summary_200.csv")
    msg = {
        "cases": len(tasks),
        "tree_fits": len(tasks) * len(VERSIONS) * len(FAMILIES),
        "workers": workers,
        "rmse_wins_over_original": int((data.xgb_mix < data.original_views).sum()),
        "rmse_wins_over_paper": int((data.xgb_mix < data.old_xgb).sum()),
        "replay_improvements": int((replay.abs_gain_vs_original_views_m > 0).sum()),
    }
    write(DEST / "audit.json", msg)
    print(
        stats.query("reference=='observed' and suite in ['five','replay']")
        .round(6)
        .to_string(index=False)
    )
    print(agg[agg.metric == "r2"].round(5).to_string(index=False))
    print(msg)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--workers", type=int, default=26)
    run(cli.parse_args().workers)
