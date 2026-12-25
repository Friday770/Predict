"""Compare search efficiency and outer scores without selecting optimizer seeds."""

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from bench import base
from common import MODELS, arrays, features, load, scores, write_json
from optimizers import BUDGET, METHODS, RUNS
from paper_grid import CONFIGS, OUT, collect_table, parameter, part
from recipe import verify_inputs


def best(task):
    z = collect_table(task)
    loss = z[:, 0]
    smin = loss.min()
    results = []
    sequences = []
    estimators = {}
    for k, name in enumerate(METHODS):
        for r in range(RUNS):
            ind = np.load(OUT / "traces" / f"{task:02}_{name}_{r:02}.npy")
            assert ind.shape == (BUDGET,) and len(np.unique(ind)) == BUDGET
            if k == 0:
                sequences.append(ind[:12])
            else:
                np.testing.assert_array_equal(ind[:12], sequences[r])
            err = loss[ind]
            j = ind[err.argmin()]
            estimates = {
                "task": task,
                "method": name,
                "run": r,
                "index": j,
                "inner_rmse": loss[j],
                "gap": loss[j] - smin,
                "exact": float(np.isclose(loss[j], smin, rtol=0, atol=1e-10)),
                "near": float(loss[j] - smin <= 0.0005),
            }
            estimates.update(
                {f"at_{i}": err[:i].min() for i in (12, 30, 60, 120, 180, 240)}
            )
            results.append(estimates)
            estimators[(name, r)] = j
    estimators[("grid", 0)] = int(loss.argmin())
    estimators[("grid_joint", 0)] = int((0.8 * loss + 0.2 * z[:, 1]).argmin())
    estimators[("paper", 0)] = CONFIGS.index((2, 0.05, 1, 5, 0.0, 0.0, 500))
    a, b = part(load(False), task)
    x, y = arrays(a)
    x = features(x, "phys")
    v = features(arrays(b)[0], "phys")
    cache = {}
    predictions = []
    for (name, r), idx in estimators.items():
        if task == 25:
            if name == "grid" and r == 0:
                m = base("paper").set_params(**parameter(idx)).fit(x, y)
                m.save_model(MODELS / "grid_98.ubj")
                write_json(
                    MODELS / "grid_98.json",
                    {
                        "index": idx,
                        "params": parameter(idx),
                        "inner_rmse": loss[idx],
                        "note": "Inner CV selection score, not a generalization estimate.",
                    },
                )
            continue
        if idx not in cache:
            cache[idx] = base("paper").set_params(**parameter(idx)).fit(x, y).predict(v)
        for group, truth, pred in zip(b.group, b.x50_m, cache[idx]):
            predictions.append(
                {
                    "repeat": task // 5,
                    "fold": task % 5,
                    "group": group,
                    "method": name,
                    "run": r,
                    "index": idx,
                    "x50_m": truth,
                    "predicted_m": float(pred),
                }
            )
    return (
        results,
        predictions,
        {
            "task": task,
            "index": int(loss.argmin()),
            "inner_rmse": smin,
            "inner_mae": z[loss.argmin(), 1],
            **parameter(loss.argmin()),
        },
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=12)
    a = p.parse_args()
    verify_inputs()
    with ProcessPoolExecutor(a.workers) as pool:
        raw = list(pool.map(best, range(26)))
    all_trials = pd.DataFrame([row for results, _, _ in raw for row in results])
    all_trials.to_csv(OUT / "searches.csv", index=False)
    pd.DataFrame([info for _, _, info in raw]).to_csv(
        OUT / "grid_best.csv", index=False
    )
    nested = all_trials[all_trials.task != 25]
    efficiency = (
        nested.groupby("method")
        .agg(
            runs=("run", "size"),
            exact_rate=("exact", "mean"),
            within_half_mm=("near", "mean"),
            median_gap=("gap", "median"),
            mean_gap=("gap", "mean"),
            p90_gap=("gap", lambda a: a.quantile(0.9)),
            mean_inner_rmse=("inner_rmse", "mean"),
        )
        .reset_index()
    )
    efficiency.to_csv(OUT / "efficiency.csv", index=False)
    d = pd.DataFrame([row for _, output, _ in raw for row in output])
    d.to_csv(OUT / "outer_predictions.csv", index=False)
    metrics = []
    for (name, run), g in d.groupby(["method", "run"]):
        assert len(g) == 490 and not g.duplicated(["repeat", "group"]).any()
        metrics.append(
            {
                "method": name,
                "run": run,
                **scores(g.x50_m.to_numpy(), g.predicted_m.to_numpy()),
            }
        )
    runs = pd.DataFrame(metrics)
    runs.to_csv(OUT / "by_run.csv", index=False)
    out = (
        runs.groupby("method")
        .agg(
            rmse=("rmse", "mean"),
            mae=("mae", "mean"),
            r2=("r2", "mean"),
            sd_rmse=("rmse", "std"),
            runs=("run", "size"),
        )
        .reset_index()
    )
    out.to_csv(OUT / "metrics.csv", index=False)
    # Verify the independent benchmark matches the same fixed-parameter control.
    old = pd.read_csv(
        OUT.parent / "evaluation" / "nested" / "predictions.csv"
    ).sort_values(["repeat", "group"])
    re = d[d.method == "paper"].sort_values(["repeat", "group"])
    np.testing.assert_allclose(old.paper_m, re.predicted_m, atol=2e-7, rtol=0)
    print(efficiency.to_string(index=False))
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
