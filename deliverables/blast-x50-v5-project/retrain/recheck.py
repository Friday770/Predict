"""Independent refits, original splits, leave-one-out and small input changes."""

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from retrain.base import RESULTS, ROOT, arr, csv, plans, read, scores, write
from retrain.clean import reduce
from retrain.domain import continuous
from retrain.methods import booster, six
from retrain.power import ANCHOR, alternatives, weights
from retrain.resample import repeats
from retrain.strata import adjust

DEST = RESULTS / "recheck"
MODELS = ["point", "lite", "old_material", "continuous", "bounded_xgb", "old_xgb"]
LIMITS = [("e", 6, 0.01), ("xb", 5, 0.01)]


def run_split(job):
    x, y, n, q, perturb = job
    ym = adjust(x, y, n)["slope_lite"]
    yb = reduce(x, y, n, "bounded")
    models = [booster().fit(six(x), a) for a in [y, ym, yb]]

    def factors(a):
        t = six(a)
        return np.column_stack(
            [
                alternatives(x, b, n, a, m.predict(t).astype(float))
                for b, m in zip([y, ym], models)
            ]
        )

    def original(a):
        return factors(a) @ weights(ANCHOR)

    def smooth(a):
        return continuous(x, a, original)

    f = factors(q)
    result = {
        "point": f @ weights(ANCHOR),
        "lite": f @ weights(np.array([1, 1, 0, 0, 0.5])),
        "old_material": f @ weights(np.array([0, 0, 0, 1, 0.5])),
        "continuous": smooth(q),
        "bounded_xgb": models[2].predict(six(q)).astype(float),
        "old_xgb": models[0].predict(six(q)).astype(float),
    }
    if perturb:
        for tag, j, epsilon in LIMITS:
            for sign, direction in [(-1, "down"), (1, "up")]:
                v = q.copy()
                v[:, j] += sign * epsilon
                for model, fn in [("point", original), ("continuous", smooth)]:
                    result[f"{model}_{tag}_{direction}"] = fn(v)
    return pd.DataFrame(result)


def checks(d):
    yield from plans(d)[:-1]
    orig = pd.read_csv(ROOT / "data" / "splits.csv")
    np.testing.assert_array_equal(d.members, orig.members)
    for r in range(5):
        for k in range(5):
            subset = orig["outer_" + str(r)].to_numpy() == k
            yield "previous", r, k, np.flatnonzero(~subset), np.flatnonzero(subset)
    for i in range(len(d)):
        yield "loo", 0, i, np.delete(np.arange(len(d)), i), np.array([i])
    for r, t, v in repeats(d):
        yield "resampling", r, 0, t, v


def main(workers):
    DEST.mkdir(exist_ok=True, parents=True)
    raw, d = read()
    x, y, n, _ = arr(d)
    tasks = list(checks(d))
    jobs = [(x[t], y[t], n[t], x[v], name == "five") for name, _, _, t, v in tasks]
    with ProcessPoolExecutor(workers) as pool:
        outputs = list(pool.map(run_split, jobs))
    rows = []
    for (name, r, k, t, v), p in zip(tasks, outputs):
        f = (
            d.iloc[v][["members", "group", "y", "e_gpa"]]
            .reset_index(drop=True)
            .rename(columns={"y": "observed"})
        )
        f["suite"] = name
        f["repeat"] = r
        f["fold"] = k
        rows.append(pd.concat([f, p], axis=1))
    tab = pd.concat(rows, ignore_index=True)
    base = pd.read_csv(RESULTS / "review" / "predictions.csv.gz")
    assert not tab.duplicated(["suite", "repeat", "group"]).any()
    for name in [
        "point",
        "lite",
        "old_material",
        "old_xgb",
        "bounded_xgb",
        "observed",
        "group",
    ]:
        np.testing.assert_allclose(
            tab[name].values[: len(base)], base[name], atol=1e-10, rtol=0
        )
    csv(tab, DEST / "predictions.csv.gz")
    archive = pd.read_csv(
        ROOT / "results" / "evaluation" / "nested" / "predictions.csv"
    )
    join = tab[tab.suite == "previous"].merge(
        archive[["group", "repeat", "fold", "predicted_m", "paper_m", "x50_m"]],
        on=["group", "repeat", "fold"],
        validate="one_to_one",
    )
    assert len(join) == 490
    np.testing.assert_allclose(join.observed, join.x50_m, atol=1e-12, rtol=0)
    np.testing.assert_allclose(join.old_xgb, join.paper_m, atol=1e-12, rtol=0)
    out = []
    for name, group in tab.groupby("suite"):
        if name == "resampling":
            continue
        names = MODELS.copy()
        if name == "previous":
            group = join.rename(columns={"predicted_m": "first_pso"})
            names.append("first_pso")
        event = group.merge(
            raw[["group", "x50_m"]].rename(columns={"x50_m": "event_actual"}),
            on="group",
            how="inner",
        )
        for key in names:
            for ref, f, label in [
                ("observed", group, "observed"),
                ("event", event, "event_actual"),
            ]:
                out.append(
                    dict(
                        suite=name,
                        model=key,
                        n=len(f),
                        reference=ref,
                        **scores(f[label], f[key]),
                    )
                )
    means = pd.DataFrame(out)
    csv(means, DEST / "metrics.csv")
    subs = []
    for r, part in tab[tab.suite == "resampling"].groupby("repeat"):
        for key in MODELS:
            subs.append(dict(seed=r, model=key, **scores(part.observed, part[key])))
    rs = pd.DataFrame(subs)
    csv(rs, DEST / "repeated_200.csv")
    summary = rs.groupby("model")[["rmse", "mae", "r2"]].agg(["mean", "median", "std"])
    summary.columns = ["_".join(z) for z in summary.columns]
    csv(summary.reset_index(), DEST / "repeat_summary.csv")
    changes = []
    sample = tab[tab.suite == "five"]
    for model in ["point", "continuous"]:
        for tag, j, epsilon in LIMITS:
            dlt = np.concatenate(
                [
                    (sample[f"{model}_{tag}_{direction}"] - sample[model]).abs().values
                    for direction in ["down", "up"]
                ]
            )
            changes.append(
                {
                    "model": model,
                    "feature": tag,
                    "change": epsilon,
                    "n": len(dlt),
                    "mean_m": dlt.mean(),
                    "median_m": np.median(dlt),
                    "p95_m": np.quantile(dlt, 0.95),
                    "max_m": dlt.max(),
                }
            )
    s = pd.DataFrame(changes)
    csv(s, DEST / "sensitivity.csv")
    write(
        DEST / "audit.json",
        {
            "workers": workers,
            "trainings": len(jobs) * 3,
            "previous_n": len(join),
            "predictions": len(tab),
            "n_reproduced": len(base),
        },
    )
    print(
        means.query(
            "reference=='observed' and suite in ['previous','loo','five','unseen_e','replay']"
        )
        .round(5)
        .to_string(index=False)
    )
    print(s.round(6).to_string(index=False))
    print(summary.round(5).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=18)
    main(ap.parse_args().workers)
