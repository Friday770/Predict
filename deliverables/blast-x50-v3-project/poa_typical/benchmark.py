"""Table 3 controls. Training folds, POA objective, population, budget match XGBoost."""

import argparse
from time import monotonic

import numpy as np
import pandas as pd

from .base import (
    SEED,
    csv,
    data,
    digest,
    group,
    index,
    inner,
    parts,
    transform,
    typical,
    write,
)
from .pelican import BUDGET, search
from .point import ROOT, run, where

SPACES = {
    "rf": {
        "n_estimators": [48, 96, 144, 192],
        "max_depth": [2, 3, 4, 6, 10, None],
        "min_samples_leaf": [1, 2, 3, 5, 8],
        "max_features": [0.34, 0.5, 0.67, 0.84, 1.0],
        "bootstrap": [True, False],
    },
    "svr": {
        "C": [0.03, 0.06, 0.1, 0.2, 0.4, 0.8, 1.6, 3.2, 6.4, 12.8],
        "gamma": [0.002, 0.005, 0.01, 0.02, 0.04, 0.08, 0.16, 0.32, 0.64, 1.28],
        "epsilon": [0.001, 0.003, 0.005, 0.01, 0.02, 0.03, 0.04, 0.06, 0.08],
    },
    "cat": {
        "depth": [1, 2, 3, 4, 5],
        "iterations": [60, 120, 240, 400],
        "learning_rate": [0.01, 0.03, 0.05, 0.08, 0.12],
        "l2_leaf_reg": [0.1, 1, 3, 5, 10, 20],
        "random_strength": [0.0, 0.1, 0.5, 1.0],
    },
    "lgb": {
        "max_depth": [1, 2, 3, 4, 5],
        "num_iterations": [60, 120, 240, 400],
        "learning_rate": [0.01, 0.03, 0.05, 0.08, 0.12],
        "min_data_in_leaf": [2, 4, 6, 10, 15, 20],
        "lambda_l2": [0, 1, 5, 10, 20],
    },
}
INIT = {
    "rf": [
        [0, 0, 0, 0, 0],
        [1, 1, 1, 1, 1],
        [2, 2, 2, 2, 0],
        [3, 3, 3, 3, 0],
        [1, 4, 0, 4, 0],
        [3, 5, 0, 4, 1],
    ],
    "svr": [[0, 9, 2], [2, 7, 0], [4, 5, 4], [6, 3, 6], [8, 1, 8], [9, 0, 3]],
    "cat": [
        [0, 3, 3, 0, 1],
        [1, 2, 2, 1, 0],
        [2, 1, 4, 2, 3],
        [3, 1, 1, 3, 1],
        [4, 0, 1, 4, 2],
        [2, 3, 0, 5, 3],
    ],
    "lgb": [
        [0, 3, 3, 0, 1],
        [1, 2, 2, 1, 0],
        [2, 1, 4, 2, 3],
        [3, 1, 1, 3, 1],
        [4, 0, 1, 4, 2],
        [2, 3, 0, 5, 4],
    ],
}


def fit_predict(kind, x, y, q, p):
    if kind == "rf":
        from sklearn.ensemble import RandomForestRegressor

        return (
            RandomForestRegressor(**p, random_state=2026, n_jobs=1).fit(x, y).predict(q)
        )
    if kind == "svr":
        from sklearn.svm import SVR

        a = x.mean(0)
        b = x.std(0)
        b[b < 1.0e-9] = 1.0
        return SVR(kernel="rbf", **p).fit((x - a) / b, y).predict((q - a) / b)
    if kind == "cat":
        from functools import partial

        from catboost import CatBoostRegressor, Pool

        m = CatBoostRegressor(
            **p,
            loss_function="RMSE",
            random_seed=2026,
            verbose=False,
            allow_writing_files=False,
            thread_count=1,
            task_type="CPU",
        )
        # Training otherwise computes post-fit feature importances with thread_count=-1.
        m.get_feature_importance = partial(m.get_feature_importance, thread_count=1)
        return m.fit(Pool(x, y, thread_count=1)).predict(
            Pool(q, thread_count=1), thread_count=1
        )
    if kind == "lgb":
        import lightgbm as lgb

        params = dict(
            objective="regression",
            feature_pre_filter=False,
            num_threads=1,
            verbosity=-1,
            force_col_wise=True,
            num_leaves=2 ** p["max_depth"],
            seed=2026,
            deterministic=True,
            **p,
        )
        m = lgb.train(params, lgb.Dataset(x, label=y), keep_training_booster=True)
        return m.predict(q, num_threads=1)
    raise ValueError(kind)


def benchmark(spec):
    task, kind, redo = spec
    folder = where(task, kind)
    folder.mkdir(exist_ok=True, parents=True)
    if (folder / "best.json").exists() and not redo:
        return task, kind, 0, "cached"
    t, _v = index()[task]
    start = monotonic()
    z = transform(data()[2])
    sets = [(r, k, b, z[a], typical(a), z[b], typical(b)) for r, k, a, b in inner(t)]

    def eval_inner(p, details=False):
        se = np.zeros(3)
        oof = []
        for r, k, b, x, y, q, vv in sets:
            pred = fit_predict(kind, x, y, q, p)
            se[r] += np.square(pred - vv).sum()
            if details:
                oof.append(
                    pd.DataFrame(
                        {
                            "group": b,
                            "repeat": r,
                            "fold": k,
                            "reference": vv,
                            "prediction": pred,
                        }
                    )
                )
        if details:
            csv(pd.concat(oof, ignore_index=True), folder / "inner.csv")
        return np.sqrt(se / len(t))

    space = SPACES[kind]
    records = search(eval_inner, space, SEED, np.array(INIT[kind]))
    tr = pd.DataFrame(records)
    tr.insert(0, "step", np.arange(1, BUDGET + 1))
    tr["best"] = tr.objective.cummin()
    csv(tr, folder / "trace.csv")
    best = min(records, key=lambda r: r["objective"])
    p = {k: best[k] for k in space}
    assert abs(eval_inner(p, True).mean() - best["objective"]) < 1e-9
    pred = fit_predict(kind, z[t], typical(t), z, p)
    ids = np.arange(len(z))
    csv(
        pd.DataFrame(
            {
                "group": ids,
                "role": np.where(np.isin(ids, t), "train", "test"),
                "prediction": pred,
            }
        ),
        folder / "pred.csv",
    )
    seconds = monotonic() - start
    write(
        folder / "best.json",
        {
            "task": task,
            "method": kind,
            "suite": group(task),
            "budget": BUDGET,
            "seed": SEED,
            "inner_group_ids": t,
            "train_N": len(t),
            "code": best["code"],
            "objective": best["objective"],
            "step": records.index(best) + 1,
            "params": p,
            "calls": tr.calls.iloc[-1],
            "rescues": (tr.phase == "rescue").sum(),
            "training_seconds": seconds,
            "trace_sha256": digest(folder / "trace.csv"),
        },
    )
    return task, kind, round(seconds, 2), round(best["objective"], 6)


def main():
    pa = argparse.ArgumentParser()
    pa.add_argument("--suites", nargs="+", default=["fixed", "cv"])
    pa.add_argument("--kinds", nargs="+", choices=SPACES, default=list(SPACES))
    pa.add_argument("--workers", type=int, default=16)
    pa.add_argument("--redo", action="store_true")
    opt = pa.parse_args()
    write(ROOT / "comparison.json", {"spaces": SPACES, "initial_indices": INIT})
    jobs = [
        (j, k, opt.redo) for s in opt.suites for j, _, _ in parts(s) for k in opt.kinds
    ]
    run(jobs, benchmark, opt.workers)


if __name__ == "__main__":
    main()
