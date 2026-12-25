from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np
import pandas as pd

from poa_typical.base import csv, data, metrics

from .base import arrays, develop
from .batch import forward
from .development import DEV
from .local import LABELS, responses
from .surface import KERNELS, monotone

OPTIONS = [
    (scale, *ab)
    for scale in [0.0, 1.0, 10.0, 100.0]
    for ab in [(0.0, 0.0), (0.02, 0.05), (0.04, 0.1)]
]
NAMES = [
    "_".join([k, l, str(int(g)), str(ap)])
    for k, l, (g, ap, ax) in product(LABELS, KERNELS, OPTIONS)
]


def run(args):
    (_r, _k, t, b), tree = args
    x, y, n, a, h = arrays(t)
    z = responses(x, y, n, a, h)
    q = data()[2][b]
    val = monotone(x, n, z, q, list(KERNELS.values()), OPTIONS)
    p = val.reshape(len(q), -1)
    p = np.where(
        (q[:, None, 6] == x[None, :, 6]).any(1, keepdims=True), p, tree[:, None]
    )
    return p, forward(q, p)


def main():
    d = pd.read_csv(DEV / "presets.csv.gz")
    with ProcessPoolExecutor(8) as pool:
        outs = list(
            pool.map(
                run,
                [
                    (entry, g.raw_tree.to_numpy())
                    for entry, (_, g) in zip(
                        develop(), d.groupby(["repeat", "fold"]), strict=True
                    )
                ],
            )
        )
    a, b = [np.vstack(s) for s in zip(*outs)]
    y = d.truth.to_numpy()
    np.savez_compressed(
        DEV / "surface.npz", one=a, joint=b, group=d.group.to_numpy(), names=NAMES
    )
    rows = []
    for label, arr in [("one", a), ("joint", b)]:
        for j, m in enumerate(NAMES):
            rows.append(dict(method=label, name=m, **metrics(y, arr[:, j])))
    tab = pd.DataFrame(rows)
    csv(tab, DEV / "surface.csv")
    for name, g in tab.groupby("method"):
        print(name, g.nsmallest(10, "rmse").round(5).to_string(index=False))


if __name__ == "__main__":
    main()
