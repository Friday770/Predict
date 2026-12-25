"""Compare the two-scale prediction, exact tuning, and feature sensitivity."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from time import monotonic

import numpy as np
import pandas as pd

from bench import base
from common import RES, arrays, features, load, write_json
from extra_folds import OUT, paired, save_results
from material_basis import RHO
from material_cache import DEST, plans
from material_search import PEN
from recipe import PRIOR, verify_inputs
from src.material import predict
from src.material_smooth import blended
from weighted import CENTER, training


def coordinates(z):
    adjusted = z + PEN * ((RHO[:, None] - 0.65) ** 2 + RHO[None, :] ** 2)
    return {
        "fixed_log": (65, 0),
        "fixed_linear": (65, 100),
        "fixed_average": (65, 50),
        "rho_log": (adjusted[:, 0].argmin(), 0),
        "material": np.unravel_index(adjusted.argmin(), adjusted.shape),
        "free_grid": np.unravel_index(z.argmin(), z.shape),
    }


def forecast(m, v, tree, coords):
    g = tree(v)
    f = {key: predict(m, v, g, RHO[i], RHO[j]) for key, (i, j) in coords.items()}
    i, j = coords["material"]
    f["continuous"] = blended(m, v, tree, RHO[i], RHO[j])
    return f


def job(a):
    idx, (name, r, _, t, v), coords = a
    d = load(False)
    x, y = arrays(d.iloc[t])
    query = arrays(d.iloc[v])[0]
    model = training(x, y, d.n.to_numpy()[t], CENTER, PRIOR)
    tree = base("paper").fit(features(x, "phys"), y)

    def estimate(z):
        return tree.predict(features(z, "phys")).astype(float)

    with np.load(DEST / "cache" / f"{idx:03}.npz") as file:
        assert np.array_equal(t, file["t"]) and np.array_equal(v, file["v"])
        np.testing.assert_array_equal(estimate(query), file["outer"])
    z = paired(d, name, r, t, v)
    z["split_id"] = idx
    pred = forecast(model, query, estimate, coords)
    for key, val in pred.items():
        z[key] = val
    z["xgb"] = estimate(query)
    deltas = None
    if name == "repeat":
        stack = []
        scenarios = []
        for field, j in [("e_gpa", 6), ("x_b", 5)]:
            for scale in ["abs001", "pct1", "pct2"]:
                for sign in [-1, 1]:
                    q = query.copy()
                    if scale == "abs001":
                        q[:, j] = np.round(q[:, j] + sign * 0.01, 2)
                    else:
                        q[:, j] *= 1 + sign * (0.01 if scale == "pct1" else 0.02)
                    stack.append(q)
                    scenarios.append((field, scale, sign))
        all_x = np.vstack(stack)
        i, j = coords["material"]
        raw = predict(model, all_x, estimate(all_x), RHO[i], RHO[j])
        smooth = blended(model, all_x, estimate, RHO[i], RHO[j])
        deltas = pd.DataFrame(
            np.repeat(scenarios, len(v), axis=0), columns=["field", "change", "sign"]
        )
        deltas["split_id"] = idx
        deltas["group"] = np.tile(v, len(scenarios))
        deltas["material"] = raw - np.tile(z.material, len(scenarios))
        deltas["continuous"] = smooth - np.tile(z.continuous, len(scenarios))
    return z, deltas, list(pred)


def main(workers):
    verify_inputs()
    d = load(False)
    all_jobs = plans(d)
    with np.load(DEST / "surface.npz") as f:
        loss = f["loss"]
        np.testing.assert_array_equal(f["grid"], RHO)
    cfg = []
    args = []
    for i, job_args in enumerate(all_jobs):
        name, _r, _, t, v = job_args
        co = coordinates(loss[i])
        for key, (j, k) in co.items():
            cfg.append(
                {
                    "split_id": i,
                    "suite": name,
                    "model": key,
                    "rho": RHO[j],
                    "lambda": RHO[k],
                    "inner": loss[i, j, k],
                }
            )
        if len(v):
            args.append((i, job_args, co))
        else:
            j, k = co["material"]
            write_json(
                DEST / "full.json",
                {
                    "rho": RHO[j],
                    "blend": RHO[k],
                    "suite": "exploratory",
                    "training_groups": len(t),
                },
            )
    pd.DataFrame(cfg).to_csv(DEST / "selected.csv", index=False)
    start = monotonic()
    parts = []
    deltas = []
    with ProcessPoolExecutor(workers) as pool:
        jobs = [pool.submit(job, a) for a in args]
        for i, f in enumerate(as_completed(jobs)):
            z, delta, keys = f.result()
            parts.append(z)
            if delta is not None:
                deltas.append(delta)
            if i % 80 == 0:
                print(i + 1, "of", len(jobs), round(monotonic() - start, 1))
    data = (
        pd.concat(parts)
        .sort_values(["suite", "repeat", "group"])
        .reset_index(drop=True)
    )
    old = pd.read_csv(OUT / "calibration_search" / "predictions.csv")
    sub = data[data.split_id < 267]
    np.testing.assert_array_equal(
        sub[["repeat", "group", "split_id"]], old[["repeat", "group", "split_id"]]
    )
    np.testing.assert_allclose(sub.fixed_log, old.hps_both, atol=1e-10, rtol=0)
    first = pd.read_csv(OUT / "hier_gp" / "predictions.csv")
    next_ = pd.read_csv(RES / "exploratory" / "size" / "predictions.csv")
    next_ = next_[next_.folds.isin([3, 10])].copy()
    next_["suite"] = "fold" + next_.folds.astype(str)
    fields = ["suite", "repeat", "group", "local", "equal"]
    ref = pd.concat([a[fields] for a in [first, next_]])
    data = data.merge(ref, on=fields[:3], validate="one_to_one")
    assert len(data) == len(ref)
    save_results(DEST, data, keys + ["local", "equal", "xgb"])
    t = pd.concat(deltas, ignore_index=True).sort_values(
        ["split_id", "group", "field", "change", "sign"]
    )
    t.to_csv(
        DEST / "deltas_m.csv.gz",
        index=False,
        compression={"method": "gzip", "mtime": 0},
    )
    rows = []
    for (feat, change), f in t.groupby(["field", "change"]):
        for m in ["material", "continuous"]:
            x = f[m].abs()
            rows.append(
                {
                    "feature": feat,
                    "change": change,
                    "model": m,
                    "n": len(x),
                    "mean_m": x.mean(),
                    "p95_m": x.quantile(0.95),
                    "max_m": x.max(),
                    "over_5cm": (x > 0.05).mean(),
                }
            )
    pd.DataFrame(rows).to_csv(DEST / "stability.csv", index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    main(ap.parse_args().workers)
