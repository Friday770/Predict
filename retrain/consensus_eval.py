"""Fold-exclusive triple means and their scores on unchanged batch and raw references."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from math import comb

import numpy as np
import pandas as pd

from retrain.base import DATA, FIELDS, RESULTS, arr, csv, plans, read, scores, write
from retrain.batch_data import DESIGNS, LEVELS, transform, trials
from retrain.batch_mix import coefs, predict_parts
from retrain.consensus import KEYS, labels
from retrain.methods import booster, six

DEST = RESULTS / "consensus"
FIXED = coefs(np.array([0.70, 0.50, 0.0, 0.0, 0.20, 0.20, 0.0]))


def job(v):
    x, y, n, q = v
    calibrated, _ = labels(x, y, n)
    parts = {}
    tx = six(x)
    tq = six(q)
    for name, response in {"observed": y, **calibrated}.items():
        p = booster().fit(tx, response).predict(tq).astype(float)
        parts[name] = predict_parts(x, response, n, q, p)
    columns = {}
    for key in KEYS:
        columns[key + "_pure"] = parts[key][:, 0]
        columns[key + "_mix"] = np.column_stack([parts["observed"], parts[key]]) @ FIXED
    return pd.DataFrame(columns)


def cases(x, y, n, d):
    for name, r, k, t, v in plans(d)[:-1]:
        if name in ["five", "ten", "near", "replay", "unseen_e", "prefix", "two_e"]:
            yield name, r, k, t, v
    for trial in trials(x, y, n):
        g = trial.assignment
        for k in range(3):
            yield (
                trial.kind,
                trial.repeat,
                k,
                np.flatnonzero(g != k),
                np.flatnonzero(g == k),
            )


def run(workers):
    DEST.mkdir(exist_ok=True, parents=True)
    raw, d = read()
    x, y, n, _ = arr(d)
    plan = list(cases(x, y, n, d))
    jobs = [(x[t], y[t], n[t], x[v]) for *_, t, v in plan]
    with ProcessPoolExecutor(workers) as pool:
        predictions = list(pool.map(job, jobs))
    rows = []
    for (name, r, k, t, v), f in zip(plan, predictions):
        assert not set(t) & set(v)
        target, num = labels(x[v], y[v], n[v])
        a = (
            d.iloc[v][["group", "members", "e_gpa", "y"]]
            .reset_index(drop=True)
            .rename(columns={"y": "observed"})
        )
        a["suite"] = name
        a["repeat"] = r
        a["fold"] = k
        a["triples"] = num
        a["robust9"] = transform(x[v], y[v], n[v])[:, LEVELS.index("robust9")]
        for key in KEYS:
            a[key] = target[key]
        rows.append(pd.concat([a, f], axis=1))
    obs = pd.concat(rows, ignore_index=True)
    previous = pd.read_csv(RESULTS / "batch" / "predictions.csv.gz")
    prev = previous.query("target=='robust9'")[
        ["design", "repeat", "group", "adjusted_m", "fixed"]
    ].rename(columns={"design": "suite", "fixed": "typical"})
    obs = obs.merge(
        prev, on=["suite", "repeat", "group"], how="left", validate="one_to_one"
    )
    select = obs.suite.isin(DESIGNS)
    np.testing.assert_allclose(
        obs.loc[select, "adjusted_m"], obs.loc[select, "robust9"], rtol=0, atol=1e-12
    )
    csv(obs, DEST / "predictions.csv.gz")
    full, counts = labels(x, y, n)
    info = []
    for key in KEYS:
        frame = d[["group", "members", *FIELDS, "n"]].copy()
        frame["target_version"] = key
        frame["n_combinations"] = counts
        frame["x50_observed_mean_m"] = y
        frame["x50_adjusted_m"] = full[key]
        frame["delta_m"] = full[key] - y
        csv(frame, DATA / f"blast_{key}.csv")
        within = frame.x50_adjusted_m - frame.groupby("e_gpa").x50_adjusted_m.transform(
            "mean"
        )
        info.append(
            {
                "version": key,
                "modified": int((abs(frame.delta_m) > 1e-10).sum()),
                "within_e_sd_m": np.sqrt(
                    (within**2).sum() / (len(d) - d.e_gpa.nunique())
                ),
                "mean_adjust_m": abs(frame.delta_m).mean(),
                "max_adjust_m": abs(frame.delta_m).max(),
                "over_10cm": int((abs(frame.delta_m) > 0.10 + 1e-10).sum()),
            }
        )
    stats = []
    per = []
    for suite, f in obs.groupby("suite"):
        e = f.merge(raw[["group", "x50_m"]], on="group")
        models = list(predictions[0].columns) + (
            ["typical"] if suite in DESIGNS else []
        )
        for m in models:
            for key in ["observed", "event", "robust9", *KEYS]:
                z, ref = (e, "x50_m") if key == "event" else (f, key)
                stats.append(
                    dict(
                        suite=suite,
                        reference=key,
                        model=m,
                        n=len(z),
                        **scores(z[ref], z[m]),
                    )
                )
            if suite in DESIGNS:
                for r, g in f.groupby("repeat"):
                    per.append(
                        dict(
                            suite=suite,
                            repeat=r,
                            model=m,
                            **scores(g.robust9, g[m]),
                            **{
                                "obs_" + k: v
                                for k, v in scores(g.observed, g[m]).items()
                            },
                        )
                    )
    summary = pd.DataFrame(stats)
    csv(summary, DEST / "metrics.csv")
    csv(pd.DataFrame(per), DEST / "per_round.csv")
    csv(pd.DataFrame(info), DEST / "dispersion.csv")
    table = d[["group", "members", "e_gpa", "y"]].copy()
    table["n_combinations"] = counts
    table["consensus_m"] = full["consensus"]
    for kind in ["all", *DESIGNS]:
        z = obs[select] if kind == "all" else obs[obs.suite == kind]
        dist = z.groupby("group").robust9
        for measure in ["mean", "std", "min", "max"]:
            table[f"{kind}_{measure}_m"] = dist.agg(measure)
    csv(table, DEST / "assignment_sensitivity.csv")
    write(
        DEST / "run.json",
        {
            "jobs": len(jobs),
            "workers": workers,
            "tree_fits": len(jobs) * (len(KEYS) + 1),
            "max_combinations": int(counts.max()),
            "n_combinations": sum(
                comb(int(q), min(3, int(q))) for q in d.e_gpa.value_counts()
            ),
            "weights": FIXED,
        },
    )
    print(pd.DataFrame(info).round(5).to_string(index=False))
    print(
        summary.query(
            "suite in ['random','spread','range'] and reference=='robust9' and model in ['consensus_mix','typical','consensus_pure','consensus_cap_mix']"
        )
        .round(5)
        .to_string(index=False)
    )
    print(table.nlargest(4, "all_std_m").iloc[:, :10].round(4).to_string(index=False))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--workers", type=int, default=20)
    run(cli.parse_args().workers)
