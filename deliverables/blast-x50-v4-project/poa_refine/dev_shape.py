"""Development on the old 78 conditions, never on the 20 held-out responses."""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from poa_typical.base import csv, data, index, metrics, write

from .base import arrays, develop
from .development import DEV
from .direction import directed
from .isotonic import SPEC, surface


def work(fold):
    _r, _k, t, b = fold
    return surface(arrays(t), data()[2][b], SPEC)


def main():
    a = pd.read_csv(DEV / "presets.csv.gz")
    b = pd.read_csv(DEV / "rank_predictions.csv.gz")
    np.testing.assert_array_equal(a.group, b.group)
    assert not np.isin(a.group, index()["fixed"][1]).any()
    with ProcessPoolExecutor(6) as pool:
        fitted = list(pool.map(work, develop()))
    col1, col2 = [], []
    for (r, k, t, v), (_, g), local in zip(
        develop(), a.groupby(["repeat", "fold"]), fitted, strict=True
    ):
        np.testing.assert_array_equal(v, g.group)
        tree = g.soft_tree.to_numpy()[:, None]
        q = data()[2][v]
        w = np.where(np.isin(q[:, 6], data()[2][t, 6]), 0.1, 1.0)[:, None]
        own = local * (1.0 - w) + tree * w
        peer = b.loc[g.index, "flex-mixed-0.1-one"].to_numpy()
        joint = directed(q, own, np.broadcast_to(peer[:, None], own.shape), flat=True)
        col1.append(own)
        col2.append(joint)
    rows, choices = [], {}
    out = a[["repeat", "fold", "group", "truth"]].copy()
    for mode, columns in [("single", col1), ("joint", col2)]:
        pred = np.vstack(columns)
        for i, (label, decay, slopes) in enumerate(SPEC):
            rows.append(
                dict(
                    mode=mode,
                    idx=i,
                    label=label,
                    decay=decay,
                    p=slopes[0],
                    u=slopes[1],
                    **metrics(a.truth, pred[:, i]),
                )
            )
            out[f"{mode}_{i}"] = pred[:, i]
        best = min(rows[-len(SPEC) :], key=lambda v: (v["rmse"], v["mae"]))
        choices[mode] = best
    csv(pd.DataFrame(rows), DEV / "shape.csv")
    csv(out, DEV / "shape_predictions.csv.gz")
    write(DEV / "choice_shape.json", choices)
    print(choices)


if __name__ == "__main__":
    main()
