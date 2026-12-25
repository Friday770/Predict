"""Replay all fixed controls with the same outer masks and compare conditional predictors."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import numpy as np
import pandas as pd

from poa_typical.base import OUT as OLD
from poa_typical.base import csv, data
from poa_typical.baselines import one as previous
from retrain.batch_mix import predict_parts

from .adapt import members
from .base import OUT, arrays, tasks
from .batch import forward
from .candidates import grid
from .final_model import local
from .local import responses


@lru_cache(maxsize=12)
def pool_grid(mode, order):
    return grid(mode, order)


def previous_tree(key, method):
    root = OUT / "reference" if key.startswith("fresh_") else OLD / "point"
    df = pd.read_csv(root / method / key / "pred.csv")
    np.testing.assert_array_equal(df[df.role == "train"].group, tasks()[key][0])
    np.testing.assert_array_equal(df.group, np.arange(98))
    return df.prediction.to_numpy()


def segmented(x, t, v, p):
    out = np.zeros_like(p)
    for ix in [t, v]:
        if len(ix):
            out[ix] = forward(x[ix], p[ix])
    return out


def one(key):
    t, v = tasks()[key]
    ar = arrays(t)
    x, y, n, a, _h = ar
    q = data()[2]
    seen = (q[:, None, 6] == x[None, :, 6]).any(1)
    d = previous("extra", (t, v))
    d["task"] = key
    for m in ["poa", "mixed"]:
        d[m] = previous_tree(key, m)
    for k in ["mono", "flex", "batch"]:
        d["local_" + k] = np.where(seen, local(k, *ar, q), d.poa)
    d["local_typical"] = np.where(seen, local("flex", *ar[:4], a, q), d.poa)
    d["local_means"] = np.where(seen, local("flex", *ar[:4], y, q), d.poa)
    raw = predict_parts(x, y, n, q, d.paper_raw.to_numpy())
    d["v2_material_raw"] = raw[:, 0]
    d["v2_trend_raw"] = raw[:, 6]
    d["v2_balanced"] = 0.80 * raw[:, 0] + 0.16 * raw[:, 3] + 0.04 * raw[:, 4]
    labels = responses(*ar)
    for mode in ["mono", "flex", "simple"]:
        with np.load(OUT / "kernel/nested" / mode / (key + ".npz")) as s:
            np.testing.assert_array_equal(t, s["ids"])
            cfg = pool_grid(mode, int(s["order"]))[s["top"].ravel()]
        pred = members(x, n, labels, q, cfg)
        for i, tag in enumerate(["one", "joint"]):
            for count in [1, 256]:
                p = pred[:, i * 256 : i * 256 + count].mean(1)
                p = np.where(seen, p, d.poa)
                if tag == "joint":
                    src = q.copy()
                    if mode == "mono":
                        src[:, 4:6] = 1.0
                    p = segmented(src, t, v, p)
                d[f"nested_{mode}_{tag}_{count}"] = p
    cols = [
        "poa",
        "mixed",
        "v2",
        "v2_material_raw",
        "v2_trend_raw",
        "v2_balanced",
        "local_batch",
        "local_means",
        "local_typical",
        "local_flex",
        "paper_raw",
    ]
    sm = segmented(q, t, v, d[cols].to_numpy())
    d[["joint_" + name for name in cols]] = sm
    d["train_same_e"] = (q[:, None, 6] == x[None, :, 6]).sum(1)
    d["train_same_e_xb"] = (q[:, None, 5:] == x[None, :, 5:]).all(2).sum(1)
    return d


def main(workers):
    with ProcessPoolExecutor(workers) as pool:
        results = []
        for n, f in enumerate(pool.map(one, tasks()), 1):
            results.append(f)
            if n % 50 == 0:
                print(n, "/", len(tasks()), flush=True)
        out = pd.concat(results, ignore_index=True)
    older = pd.read_csv(OLD / "review/point_all.csv.gz")
    for g, cols in [
        (older, ["poa", "mixed", "v2", "paper", "paper_raw", "typical_e"]),
        (pd.read_csv(OLD / "resplit/predictions.csv.gz"), ["poa", "mixed", "v2"]),
    ]:
        if "task" not in g:
            g["task"] = np.where(g.seed == 42, "fixed", "ward_" + g.seed.astype(str))
        check = g.merge(out, on=["task", "group"], validate="one_to_one")
        assert len(g) == len(check)
        for k in cols:
            np.testing.assert_allclose(
                check[k + "_x"], check[k + "_y"], rtol=0, atol=2.0e-12
            )
        print("verified", len(check), cols)
    csv(out, OUT / "controls.csv.gz")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--workers", type=int, default=6)
    main(cli.parse_args().workers)
