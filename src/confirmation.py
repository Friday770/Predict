"""Compare training recipes under new repeated resampling of development data."""

from time import monotonic

import numpy as np
import pandas as pd

from common import RES, arrays, cv, load, report_cv, scores
from mlp import init_gpu
from swarm import train_swarm
from weighted import CENTER, NAMES, predict, training


def train_and_evaluate(df, reps, seed):
    import torch

    init_gpu()
    torch.set_float32_matmul_precision("highest")
    ps = {}
    search_log = []
    start = monotonic()
    yall = arrays(df)[1]
    for index, (r, t, v) in enumerate(cv(len(df), reps, seed=seed)):
        d = df.iloc[t]
        z = df.iloc[v]
        x, y = arrays(d)
        n = d.n.to_numpy()
        xz = arrays(z)[0]

        def measure(key, q, prior, x=x, y=y, n=n, xz=xz, r=r, v=v):
            if key not in ps:
                ps[key] = np.full((reps, len(df)), np.nan)
            ps[key][r, v] = predict(training(x, y, n, q, prior), xz)

        for prior in [(0.0, 0.0), (-0.1, 0.2)]:
            tag = "no_prior" if not prior[0] else "prior"
            measure(tag + "_center", CENTER, prior)
            for axes, method, reg in [
                ((1, 7, 9), "regularized", 0.003),
                ((1, 7, 9), "pso", 0.003),
                ((1, 7, 9), "random", 0.003),
                ((1, 7, 9), "regularized", 0.015),
                ((1, 7, 9), "regularized", 0.0),
                ((7,), "regularized", 0.003),
            ]:
                q, inner, _h = train_swarm(
                    d,
                    steps=24,
                    reps=5,
                    axes=axes,
                    prior=prior,
                    method=method,
                    penalty=reg,
                    seed=16453,
                )
                label = f"{tag}_{len(axes)}d_{method}_{reg}"
                measure(label, q, prior)
                search_log.append(
                    dict(
                        fold=index,
                        recipe=label,
                        **scores(y, inner.mean(0)),
                        **dict(zip(NAMES, q.mean(0))),
                    )
                )
        if (index + 1) % 5 == 0:
            print(index + 1, "time", round(monotonic() - start, 1), "s")
    dest = RES / "dev" / "confirm"
    tab = report_cv(dest, yall, ps)
    print(tab.to_string(index=False))
    print(
        "rmse_sd",
        [
            (k, round(np.sqrt(((p - yall) ** 2).mean(1)).std(), 4))
            for k, p in ps.items()
        ],
    )
    pd.DataFrame(search_log).to_csv(dest / "folds.csv", index=False)


if __name__ == "__main__":
    train_and_evaluate(load(), 20, seed=5012026)
