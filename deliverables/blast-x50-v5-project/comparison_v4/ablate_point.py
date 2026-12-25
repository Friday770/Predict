"""Check the fourth-stage point predictor and change one component per comparison."""

import argparse

import numpy as np
import pandas as pd

from poa_refine.base import arrays
from poa_refine.batch import forward
from poa_refine.final_model import components, local
from poa_typical.base import config, csv, data, transform
from poa_typical.point import fit_point, matrix, run

from .common import ABLATE, ALL, OUT, check_input, point_path, tasks

DEST = OUT / "batch_point"


def predict(key):
    t, v = tasks()[key]
    x = data()[2]
    ar = arrays(t)
    xt, y, _, a, h = ar
    base = point_path(key, "batch")
    inf = config(base / "best.json")
    np.testing.assert_array_equal(t, inf["inner_group_ids"])
    cfg = inf["params"]

    def tree(label=h, view="poa"):
        z = transform(x, view)
        return (
            fit_point(matrix(z[t], label), cfg, view).predict(matrix(z)).astype(float)
        )

    offset, w = components("batch", ar, x)
    main = tree()
    pre = offset + w * main
    seen = np.isin(x[:, 6], xt[:, 6])
    loc = local("batch", *ar, x)
    np.testing.assert_allclose(offset, (1.0 - w) * loc, rtol=0, atol=1e-13)
    np.testing.assert_array_equal(w, np.where(seen, 0.1, 1.0))
    raw_local = local("flex", xt, y, ar[2], a, y, x)
    typ_local = local("flex", xt, y, ar[2], a, a, x)
    inputs = {
        "batch": pre,
        "no_local": main,
        "no_tree": np.where(seen, loc, main),
        "labels_raw": (1 - w) * raw_local + w * tree(y),
        "labels_typical": (1 - w) * typ_local + w * tree(a),
        "no_tree_cap": offset + w * tree(0.7 * a + 0.3 * y),
        **{"tree_" + k: offset + w * tree(view=k) for k in ABLATE},
    }
    values = np.maximum(0, np.column_stack(list(inputs.values())))
    pred = np.empty_like(values)
    for ids in (t, v):
        pred[ids] = forward(x[ids], values[ids])
    result = pd.DataFrame(pred, columns=list(inputs))
    result["no_batch"] = np.maximum(0, pre)
    result["tree_single"] = main
    result["seen_E"] = seen
    result["group"] = np.arange(98)
    result["role"] = np.where(np.isin(result.group, t), "train", "test")
    result["task"] = key
    old = pd.read_csv(base / "pred.csv")
    np.testing.assert_array_equal(old.role, result.role)
    np.testing.assert_array_equal(old.group, result.group)
    for field, actual in (
        ("offset", offset),
        ("factor", w),
        ("tree", main),
        ("prediction", result.batch),
    ):
        np.testing.assert_allclose(old[field], actual, rtol=0, atol=1e-12)
    return result


def job(key):
    file = DEST / (key + ".csv")
    if file.is_file():
        return key, "cached"
    d = predict(key)
    csv(d, file)
    return key, int(d.seen_E.sum())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=5)
    args = ap.parse_args()
    check_input()
    run(ALL, job, args.workers)
