"""Verify each selected 64, the training mask, and independently recomputed scores."""

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from poa_typical.base import csv, data, digest, write

from .base import MODELS, arrays, select, tasks
from .batch import forward
from .gp_engine import final
from .gp_nested import CACHE, train
from .kriging import NAMES, ROOT, grid


def check(job):
    key, deep = job
    path = CACHE / (key + ".npz")
    spec = grid()
    t, _v = tasks()[key]
    with np.load(path, allow_pickle=False) as f:
        assert len(f["loss"]) == len(spec) == 4096 and np.isfinite(f["loss"]).all()
        top = f["top"]
        np.testing.assert_array_equal(f["ids"], t)
        np.testing.assert_array_equal(top, np.argsort(f["loss"], kind="stable")[:64])
        expected = final(arrays(t), data()[2], spec[top])
        np.testing.assert_allclose(f["mu"], expected, atol=1.0e-12, rtol=0.0)
        assert f["mu"].shape == (98, 64)
        diff = 0.0
        if deep:
            _key, folds, trees, y, full = train(key)
            np.testing.assert_array_equal(f["y"], y)
            np.testing.assert_array_equal(f["fixed"], full)
            use = np.unique(np.r_[top[:1], top[-1:], 0, 255, 2047, 4095])
            rows = []
            start = 0
            for ar, q in folds:
                z = final(ar, q, spec[use])
                tree = trees[start : start + len(q), None]
                rows.append(
                    forward(q, np.where(np.isnan(z), tree, 0.8 * z + 0.2 * tree))
                )
                start += len(q)
            losses = np.sqrt(np.mean((np.vstack(rows) - y[:, None]) ** 2, axis=0))
            diff = float(abs(losses - f["loss"][use]).max())
            assert diff < 2.0e-11
        if key in ["fixed", "full"]:
            write(
                MODELS / key / "kriging.json",
                {"columns": NAMES, "spec": spec[top], "indices": top, "tree": "capmat"},
            )
        return {
            "task": key,
            "train": len(t),
            "n": len(spec),
            "best": top[0],
            "loss": f["loss"][top[0]],
            "rmse_top64": np.sqrt(((f["cross"] - f["y"]) ** 2).mean()),
            "checked_inner": deep,
            "max_rmse_diff": diff if deep else None,
            "sha256": digest(path),
        }


def run(o):
    keys = select(["fixed", "full", "cv"]) if o.core else list(tasks())
    with ProcessPoolExecutor(o.workers) as pool:
        rows = []
        for i, row in enumerate(pool.map(check, [(k, o.deep) for k in keys]), 1):
            rows.append(row)
            if i % 50 == 0:
                print(i, "/", len(keys))
    a = pd.DataFrame(rows)
    suffix = "core" if o.core else "verified"
    if o.deep or not (ROOT / (suffix + ".csv")).exists():
        csv(a, ROOT / (suffix + ".csv"))
    print("GP checks", len(a), a.max_rmse_diff.max())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--core", action="store_true")
    p.add_argument("--deep", action="store_true")
    p.add_argument("--workers", type=int, default=4)
    run(p.parse_args())
