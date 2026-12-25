"""Ordinary and extremely randomized trees. Inner choice by out-of-bag error."""

import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from time import monotonic

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor

from bench import base
from common import arrays, criterion, features, load, write_json
from extra_folds import OUT, paired, reference, save_results, tasks
from recipe import PRIOR, verify_inputs
from weighted import CENTER, log_prior, predict_members, training

DEST = OUT / "forests"
SEED = 134007
NTREES = 384


def views(x, v):
    def augment(a):
        s, h, b, t, p, u, e = a.T
        one = (e[:, None] == np.unique(x[:, 6])).astype(float)
        return {
            "raw": a,
            "geology": np.column_stack([a, one, u, u, e, p]),
            "extended": np.column_stack(
                [a, one, u, u, e, t * b, h * p, s * h * p, t / h, h * b]
            ),
        }

    a, b = augment(x), augment(v)
    return [(k, a[k], b[k]) for k in a]


def job(item):
    idx, _name, _r, _fold, t, v = item
    path = DEST / "cache" / f"{idx:03}.npz"
    stamp = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    if path.exists():
        with np.load(path) as f:
            if (
                f["stamp"] == stamp
                and np.array_equal(f["t"], t)
                and np.array_equal(f["v"], v)
            ):
                return idx
    d = load(False)
    a = d.iloc[t]
    x, y = arrays(a)
    q = arrays(d.iloc[v])[0]
    n = a.n.to_numpy()
    candidates = {}
    loss = {}
    lo = log_prior(x, PRIOR)
    add = log_prior(q, PRIOR)
    for j, (key, tx, z) in enumerate(views(x, q)):
        for i, (alg, cls) in enumerate(
            [("rf", RandomForestRegressor), ("extra", ExtraTreesRegressor)]
        ):
            for log in (False, True):
                tag = f"{alg}_{key}_{'log' if log else 'raw'}"
                model = cls(
                    n_estimators=NTREES,
                    bootstrap=True,
                    oob_score=True,
                    max_features=0.8,
                    n_jobs=1,
                    random_state=SEED + 10 * j + i,
                )
                model.fit(tx, np.log(y) - lo if log else y, sample_weight=n**0.5)
                test = model.predict(z)
                inner = model.oob_prediction_
                if log:
                    test = np.exp(test + add)
                    inner = np.exp(inner + lo)
                loss[tag] = criterion(y, inner)
                candidates[tag] = test
    order = np.argsort(list(loss.values()))
    pred = np.stack(list(candidates.values()))
    candidates["all_forest"] = pred.mean(0)
    candidates["top3_oob"] = pred[order[:3]].mean(0)
    candidates["single_oob"] = pred[order[0]]
    param = np.stack((CENTER, CENTER))
    param[0, -1] = 0
    c, l = predict_members(training(x, y, n, param, PRIOR), q)
    g = (
        base("paper")
        .fit(features(x, "phys"), y)
        .predict(features(q, "phys"))
        .astype(float)
    )
    candidates["xgb"] = g
    candidates["equal"] = (c + l + g) / 3
    candidates["all_mix"] = (c + l + candidates["all_forest"]) / 3
    candidates["top3_mix"] = (c + l + candidates["top3_oob"]) / 3
    file = path.with_suffix(".tmp.npz")
    np.savez_compressed(
        file,
        stamp=stamp,
        t=t,
        v=v,
        loss=np.array(list(loss.values())),
        keys=np.array(list(loss)),
        **candidates,
    )
    file.replace(path)
    return idx


def main(workers):
    verify_inputs()
    d = load(False)
    (DEST / "cache").mkdir(exist_ok=True, parents=True)
    args = [(i, *a) for i, a in enumerate(tasks(d))]
    start = monotonic()
    with ProcessPoolExecutor(workers) as pool:
        jobs = [pool.submit(job, a) for a in args]
        for j, f in enumerate(as_completed(jobs)):
            idx = f.result()
            if j % 12 == 0:
                print(
                    j + 1,
                    "of",
                    len(jobs),
                    "finished",
                    idx,
                    "elapsed",
                    round(monotonic() - start, 1),
                )
    parts = []
    errors = []
    for i, name, r, fold, t, v in args:
        z = paired(d, name, r, t, v)
        z["split_id"] = i
        with np.load(DEST / "cache" / f"{i:03}.npz") as f:
            assert np.array_equal(t, f["t"]) and np.array_equal(v, f["v"])
            cols = [
                key for key in f.files if key not in {"stamp", "t", "v", "loss", "keys"}
            ]
            for key in cols:
                z[key] = f[key]
            top = f["keys"][np.argsort(f["loss"])[:3]]
            np.testing.assert_allclose(
                np.stack([f[q] for q in top]).mean(0), z.top3_oob
            )
            errors.append(
                {
                    "split_id": i,
                    "suite": name,
                    "top3": "|".join(top),
                    **dict(zip(f["keys"], f["loss"])),
                }
            )
        parts.append(z)
    data = (
        pd.concat(parts)
        .sort_values(["suite", "repeat", "group"])
        .reset_index(drop=True)
    )
    comp = reference()
    np.testing.assert_array_equal(
        comp[["suite", "repeat", "group"]], data[["suite", "repeat", "group"]]
    )
    np.testing.assert_allclose(comp.xgb, data.xgb, atol=1e-7)
    data["local"] = comp.local
    pd.DataFrame(errors).to_csv(DEST / "inner_oob.csv", index=False)
    write_json(
        DEST / "configuration.json",
        {"workers": workers, "trees": NTREES, "seed": SEED, "folds": len(args)},
    )
    save_results(DEST, data, cols + ["local"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=12)
    main(parser.parse_args().workers)
