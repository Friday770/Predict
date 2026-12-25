"""Exact discrete audit for fixed and full training sets. No test results in the oracle."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from time import monotonic

import numpy as np
import pandas as pd

from .base import OUT, SEED, csv, data, index, metrics, transform, typical, ytrain
from .pelican import SPACE, params, search
from .point import fit_point, folds, matrix, where
from .responsive import changes, endpoints

DEST = OUT / "stability"
CHUNK = 32
SCOPES = [(t, k) for t in ("fixed", "full") for k in ("poa", "mixed")]
SEEDS = range(SEED, SEED + 40)


@lru_cache(maxsize=2)
def inputs(task, kind):
    t = index()[task][0]
    return list(folds(t, kind))


def dest(task, kind, i):
    return DEST / "grid" / f"{task}_{kind}_{i:04}.npy"


def compute(job):
    task, kind, start = job
    path = dest(*job)
    if path.exists():
        return
    windows = inputs(task, kind)
    length = len(index()[task][0])
    scores = np.empty((CHUNK, 4, 3))
    for j in range(CHUNK):
        p = params(SPACE, 4 * (start + j))
        p["n_estimators"] = 700
        a = np.zeros((4, 3))
        for r, _, _, _, _, val, x, q in windows:
            model = fit_point(x, p)
            for k, m in enumerate(SPACE["n_estimators"]):
                pred = model.predict(q, iteration_range=(0, m))
                a[k, r] += np.sum((pred - val) ** 2)
        scores[j] = np.sqrt(a / length)
    tmp = path.with_suffix(".part.npy")
    np.save(tmp, scores.reshape(-1, 3))
    tmp.replace(path)


def run_grid(workers):
    (DEST / "grid").mkdir(exist_ok=True, parents=True)
    jobs = [
        (t, k, i)
        for t, k in SCOPES
        for i in range(0, 2048, CHUNK)
        if not dest(t, k, i).exists()
    ]
    print("computed path segments to schedule", len(jobs), flush=True)
    go = monotonic()
    with ProcessPoolExecutor(workers) as p:
        futs = [p.submit(compute, job) for job in jobs]
        for i, f in enumerate(as_completed(futs), 1):
            f.result()
            if (i % 8) == 0 or i == len(futs):
                print(
                    "grid",
                    i,
                    "/",
                    len(jobs),
                    "elapsed",
                    round(monotonic() - go, 2),
                    flush=True,
                )


@lru_cache(maxsize=4)
def table(task, kind):
    a = np.concatenate([np.load(dest(task, kind, i)) for i in range(0, 2048, CHUNK)])
    assert a.shape == (8192, 3)
    return a


def repeat(job):
    task, kind, seed, div = job
    tab = table(task, kind)
    shape = tuple(map(len, SPACE.values()))

    def score(p):
        j = np.ravel_multi_index(
            tuple(choices.index(p[key]) for key, choices in SPACE.items()), shape
        )
        return tab[j]

    records = search(score, seed=seed, diverse=div)
    frame = pd.DataFrame(records)
    k = int(frame.objective.argmin())
    if seed == SEED and (not div or kind == "poa"):
        trial = pd.read_csv(where(task, "diverse" if div else kind) / "trace.csv")
        np.testing.assert_array_equal(frame.code, trial.code)
        np.testing.assert_allclose(
            frame.objective, trial.objective, atol=2.0e-12, rtol=0
        )
    method = "Diverse" if div else "POA"
    code = records[k]["code"]
    return (
        {
            "task": task,
            "kind": kind,
            "method": method,
            "seed": seed,
            "code": code,
            "objective": records[k]["objective"],
            "best_at": k + 1,
            "rescue": (frame.phase == "rescue").sum(),
            "calls": records[-1]["calls"],
        },
        frame.code.to_numpy(),
        frame.objective.cummin().to_numpy(),
    )


def audit(workers):
    jobs = [(t, k, s, d) for t, k in SCOPES for d in (False, True) for s in SEEDS]
    with ProcessPoolExecutor(workers) as p:
        all_runs = list(p.map(repeat, jobs))
    np.savez_compressed(
        DEST / "traces.npz",
        codes=np.stack([z[1] for z in all_runs]),
        running=np.stack([z[2] for z in all_runs]),
    )
    rows = pd.DataFrame([item[0] for item in all_runs])
    tests = []
    summaries = []
    z = transform(data()[2])
    for (task, kind), sub in rows.groupby(["task", "kind"]):
        tab = table(task, kind)
        g = int(np.argmin(tab.mean(1)))
        t, v = index()[task]
        d = matrix(z[t], ytrain(t, kind)[1])
        check = endpoints(z, t, t)
        vals = matrix(z)
        for j in sorted(set(sub.code) | {g}):
            p = params(SPACE, j)
            m = fit_point(d, p)
            pf, xb = changes(m, check)
            predicted = m.predict(vals).astype(float)
            rec = {
                "task": task,
                "kind": kind,
                "code": j,
                "pf_flat": (pf < 1.0e-7).sum(),
                "xb_flat": (xb < 1.0e-7).sum(),
                "grid_code": g,
                "grid_objective": tab[g].mean(),
            }
            if len(v):
                rec.update(metrics(typical(v), predicted[v]))
            tests.append(rec)
        csv(
            pd.DataFrame(
                {
                    "code": np.arange(len(tab)),
                    "objective": tab.mean(1),
                    "r1": tab[:, 0],
                    "r2": tab[:, 1],
                    "r3": tab[:, 2],
                }
            ),
            DEST / f"{task}_{kind}.csv.gz",
        )
    checks = pd.DataFrame(tests)
    csv(checks, DEST / "winners.csv")
    merged = rows.merge(
        checks, on=["task", "kind", "code"], how="left", validate="many_to_one"
    )
    merged["regret_mm"] = (merged.objective - merged.grid_objective) * 1000
    assert merged.regret_mm.min() > -1.0e-9
    csv(merged, DEST / "seeds.csv")
    for (t, k, m), g in merged.groupby(["task", "kind", "method"]):
        rec = {
            "task": t,
            "kind": k,
            "method": m,
            "N": len(g),
            "grid_objective": g.grid_objective.iloc[0],
            "hits": int((g.regret_mm < 1e-9).sum()),
            "regret_mm": g.regret_mm.mean(),
            "unique_best": g.code.nunique(),
            "pf_flat_all": int((g.pf_flat == len(index()[t][0])).sum()),
        }
        if t == "fixed":
            for c in ["r2", "rmse", "mae"]:
                for pct in [10, 50, 90]:
                    rec[c + str(pct)] = np.percentile(g[c], pct)
        summaries.append(rec)
    result = pd.DataFrame(summaries)
    csv(result, DEST / "summary.csv")
    print(result.round(6).to_string(index=False))


if __name__ == "__main__":
    pa = argparse.ArgumentParser()
    pa.add_argument("--workers", type=int, default=20)
    opt = pa.parse_args()
    run_grid(opt.workers)
    audit(opt.workers)
