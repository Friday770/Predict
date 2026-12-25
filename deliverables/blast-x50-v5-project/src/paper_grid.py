"""Exhaustive benchmark on the original seven-dimensional paper search space.

Each 700-tree trajectory also supplies predictions at 200, 350 and 500 trees.
For a given inner fold the DMatrix is reused, but each trajectory is fitted
from scratch. Outer validation labels are never passed into search functions.
"""

import argparse
import hashlib
import itertools
from concurrent.futures import ProcessPoolExecutor, as_completed
from time import monotonic

import numpy as np
import pandas as pd
import xgboost as xgb

from common import RES, arrays, cv, features, load
from recipe import verify_inputs

SPACE = {
    "max_depth": [1, 2],
    "learning_rate": [0.01, 0.02, 0.03, 0.05],
    "min_child_weight": [1, 3, 5, 10],
    "reg_lambda": [5, 10, 20, 30],
    "reg_alpha": [0.0, 0.003, 0.01, 0.03],
    "gamma": [0.0, 0.0001, 0.001, 0.003],
    "n_estimators": [200, 350, 500, 700],
}
CONFIGS = list(itertools.product(*SPACE.values()))
OUT = RES / "paper_grid"
CHUNK = 64
FIXED_PARAMS = {
    "objective": "reg:squarederror",
    "monotone_constraints": "(0,0,0,-1,1,0)",
    "seed": 2026,
    "nthread": 1,
    "tree_method": "hist",
    "device": "cpu",
}


def parameter(k):
    return dict(zip(SPACE, CONFIGS[k]))


def part(d, task):
    if task == 25:
        return d, d.iloc[:0]
    val = d["outer_" + str(task // 5)] == task % 5
    return d[~val], d[val]


def part_file(task, index):
    return OUT / "cache" / f"task{task:02}_{index:04}.npz"


def all_data(task):
    d, _ = part(load(False), task)
    x, y = arrays(d)
    x = features(x, "phys")
    splits = cv(len(d), 3, seed=8040)
    return (
        x,
        y,
        [
            (
                xgb.DMatrix(x[t], label=y[t], nthread=1),
                xgb.DMatrix(x[v], nthread=1),
                r,
                v,
            )
            for r, t, v in splits
        ],
    )


def run_path(dm, params, N):
    a = np.empty((4, 3, N), dtype=np.float32)
    params = {**FIXED_PARAMS, **params}
    params.pop("n_estimators")
    for train, test, r, v in dm:
        mod = xgb.train(params, train, num_boost_round=700)
        for j, m in enumerate(SPACE["n_estimators"]):
            a[j, r, v] = mod.predict(test, iteration_range=(0, m))
    return a


def compute(job):
    task, index = job
    start = monotonic()
    path = part_file(task, index)
    x, y, dm = all_data(task)
    first = 4 * index
    a = np.empty((CHUNK * 4, 3, len(y)), dtype=np.float32)
    for i in range(CHUNK):
        a[4 * i : 4 * i + 4] = run_path(dm, parameter(first + 4 * i), len(y))
    err = a.astype(float) - y
    # Equation (7) averages the three complete OOF RMSEs.
    per_rep = np.sqrt((err**2).mean(axis=2))
    rmse = per_rep.mean(axis=1)
    assert np.isfinite(rmse).all()
    dest = path.with_suffix(".tmp.npz")
    np.savez_compressed(
        dest,
        rmse=rmse,
        per_rep=per_rep,
        mae=np.abs(err).mean(axis=(1, 2)),
        group_hash=np.array(hashlib.sha256(x.tobytes()).hexdigest()),
        first=first,
    )
    dest.replace(path)
    return task, index, round(monotonic() - start, 1), rmse.min()


def collect_table(task):
    rows = []
    d, _ = part(load(False), task)
    h = hashlib.sha256(features(arrays(d)[0], "phys").tobytes()).hexdigest()
    for i in range(0, len(CONFIGS) // 4, CHUNK):
        with np.load(part_file(task, i)) as file:
            assert file["first"] == i * 4 and str(file["group_hash"]) == h
            rows.append(np.column_stack([file["rmse"], file["mae"], file["per_rep"]]))
    table = np.vstack(rows)
    assert table.shape == (8192, 5) and np.isfinite(table).all()
    return table


def verify_paths():
    from bench import base

    x, y, dm = all_data(25)
    for index in (0, 1732, 7168, 8191):
        tr, te, _, v = dm[0]
        par = parameter(index)
        par.pop("n_estimators")
        bst = xgb.train({**FIXED_PARAMS, **par}, tr, num_boost_round=700)
        t = cv(len(y), 3, seed=8040)[0][1]
        for trees in SPACE["n_estimators"]:
            fresh = (
                base("paper")
                .set_params(**par, n_estimators=trees)
                .fit(x[t], y[t])
                .predict(x[v])
            )
            np.testing.assert_array_equal(
                fresh, bst.predict(te, iteration_range=(0, trees))
            )
    print("Checked all four tree counts on four paths against fresh fitting.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=26)
    opt = parser.parse_args()
    verify_inputs()
    (OUT / "cache").mkdir(exist_ok=True, parents=True)
    pd.DataFrame(CONFIGS, columns=list(SPACE)).to_csv(
        OUT / "configs.csv", index_label="index"
    )
    verify_paths()
    jobs = [
        (t, i)
        for t in [25, *range(25)]
        for i in range(0, len(CONFIGS) // 4, CHUNK)
        if not part_file(t, i).exists()
    ]
    start = monotonic()
    print("Total jobs to run", len(jobs), "workers", opt.workers)
    with ProcessPoolExecutor(opt.workers) as pool:
        fs = [pool.submit(compute, job) for job in jobs]
        for j, f in enumerate(as_completed(fs)):
            t, i, dt, score = f.result()
            if j % 10 == 0 or (j + 1) == len(fs):
                print(
                    j + 1,
                    "of",
                    len(fs),
                    "last task",
                    t,
                    "path",
                    i,
                    "took",
                    dt,
                    "s",
                    "elapsed",
                    round(monotonic() - start, 1),
                    "min RMSE",
                    score,
                )
    np.save(OUT / "scores.npy", np.stack([collect_table(i) for i in range(26)]))
    print("Grid verified. Completed", 26 * 8192, "sets of inner scores.")


if __name__ == "__main__":
    main()
