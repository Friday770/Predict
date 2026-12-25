"""Assess averaging and the hyperparameter search on held-back development folds."""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from poa_typical.base import csv, data, metrics

from .adapt import members, predict
from .base import arrays, develop
from .batch import forward
from .candidates import DIRECTIONS, grid
from .development import DEV
from .kernel_fit import FOLDER
from .local import LABELS, responses


def direction(q):
    r = q.copy()
    r[:, 4:6] = 1
    return r


def one(args):
    (r, k, t, b), frame = args
    ar = arrays(t)
    x, _y, n, _a, _h = ar
    z = responses(*ar)
    q = data()[2][b]
    np.testing.assert_array_equal(frame.group, b)
    is_seen = (q[:, None, 6] == x[None, :, 6]).any(1)
    result = {}
    paper = frame.soft_tree.to_numpy()
    for mode in DIRECTIONS:
        with np.load(FOLDER / "dev" / mode / f"dev_{r:02}_{k}.npz") as f:
            g = grid(mode, int(f["order"]))
            np.testing.assert_array_equal(f["ids"], t)
            ranks = f["top"]
        defaults = np.tile(g[0], (6, 1))
        defaults[:, 21] = np.arange(6)
        allp = np.vstack([defaults, g[ranks[0]], g[ranks[1]]])
        p = members(x, n, z, q, allp)
        if r == k == 0:
            trial = predict(x, n, z, q, allp[::5])
            np.testing.assert_allclose(
                trial[is_seen], p[is_seen, ::5], atol=1.0e-13, rtol=0
            )
        p = np.where(is_seen[:, None], p, paper[:, None])
        D = {label: p[:, j] for j, label in enumerate(LABELS)}
        for j, tag in enumerate(["single", "batch"]):
            g = p[:, 6 + j * 256 : 6 + (j + 1) * 256]
            for limit in [1, 4, 16, 64, 256]:
                D[tag + str(limit)] = g[:, :limit].mean(1)
        inp = q if mode != "mono" else direction(q)
        for weight in [0.0, 0.1, 0.2, 0.35, 0.5, 0.75]:
            mixed = (
                np.column_stack(list(D.values())) * (1 - weight)
                + paper[:, None] * weight
            )
            sm = forward(inp, mixed)
            for j, tag in enumerate(D):
                result[f"{mode}-{tag}-{weight:g}-one"] = mixed[:, j]
                result[f"{mode}-{tag}-{weight:g}-joint"] = sm[:, j]
    return pd.DataFrame(result)


def main():
    d = pd.read_csv(DEV / "presets.csv.gz")
    with ProcessPoolExecutor(9) as ex:
        pred = pd.concat(
            ex.map(
                one,
                [
                    (p, g)
                    for p, (_, g) in zip(
                        develop(), d.groupby(["repeat", "fold"]), strict=True
                    )
                ],
            ),
            ignore_index=True,
        )
    rows = []
    for m in pred:
        mode, local, tree, version = m.split("-")
        rows.append(
            dict(
                method=m,
                mode=mode,
                local=local,
                weight=float(tree),
                version=version,
                **metrics(d.truth, pred[m]),
            )
        )
    z = pd.DataFrame(rows)
    csv(z, DEV / "rank.csv")
    csv(pd.concat([d.iloc[:, :7], pred], axis=1), DEV / "rank_predictions.csv.gz")
    for _, f in z.groupby(["version", "mode"]):
        print(
            f.nsmallest(3, "rmse")[["method", "rmse", "mae", "r2"]]
            .round(5)
            .to_string(index=False)
        )
    print(
        z.query("mode=='flex' and weight==0.2")
        .pivot(index="local", columns="version", values="rmse")
        .round(5)
    )


if __name__ == "__main__":
    main()
