"""Test a narrower neural prior with conservative hyperparameter averaging."""

import time

import numpy as np
import pandas as pd
from scipy.stats import qmc

from common import RES, arrays, cv, report_cv, write_json
from gpu_search import rank_net
from mlp import init_gpu
from research import collect, output, scenarios


def candidates(n=128):
    z = qmc.Sobol(12, seed=90687).random_base2(int(np.log2(n)))
    options = []
    for a in z:
        options.append(
            {
                "view": [
                    "raw",
                    "phys",
                    "rock",
                    "rock",
                    "reduced",
                    "log",
                    "plus",
                    "lphys",
                ][int(8 * a[0])],
                "target": ["linear", "sqrt", "log", "log"][int(a[1] * 4)],
                "e": 1.0 + 5.0 * a[2],
                "cat": 1.0 + 5.0 * a[3],
                "geo": 0.08 + 0.68 * a[4],
                "p": 0.08 + 0.57 * a[5],
                "u": 0.8 + 2.0 * a[6],
                "lr": 0.0015 + 0.004 * a[7],
                "decay": 10 ** (-2.0 + 2 * a[8]),
                "jitter": float(0.10 * a[9] ** 2 if a[9] > 0.50 else 0.0),
                "huber": 10 ** (-1.2 + 1.7 * a[10]),
                "freq": float(int(a[11] * 2)),
            }
        )
    return options


def job(d, z, dest):
    opts = candidates()
    sp = cv(len(d), 3)
    results = rank_net(d, opts, sp, 8, 7861, [30, 60, 100, 160], 40)
    # Refit all settings for the same number of steps to compare tuning vs averaging.
    fixed = [(s, c, 90, None) for s, c, ep, p in results]
    from mlp import train_batch

    # No evaluation features are used to fit projections. Train batch has zero weight for validation rows.
    both = pd.concat([d, z], ignore_index=True)
    t = np.arange(len(d))
    v = len(d) + np.arange(len(z))
    # Mask target of evaluation rows even before passing to the batch routine.
    both.loc[v, "x50_m"] = 1.0
    forecasts = []
    epochs = [30, 60, 90, 100, 160]
    for i in range(0, len(fixed), 64):
        pred = train_batch(
            both,
            [row[1] for row in fixed[i : i + 64]],
            16,
            [(0, t, v)],
            epochs,
            activation="relu",
            seed=6617,
        )
        forecasts.extend(
            [{e: pred[e][j, 0, v] for e in epochs} for j in range(len(pred[90]))]
        )
    phat = np.array([row[ep] for row, (_, _, ep, p) in zip(forecasts, results)])
    mid = np.array([row[90] for row in forecasts])
    out = {f"limited_{k}": phat[:k].mean(0) for k in [1, 4, 16, 48, 128]}
    out.update({f"limit90_{k}": mid[:k].mean(0) for k in [1, 4, 16, 48, 128]})
    write_json(
        dest / "selected.json",
        [{"objective": s, "cfg": c, "epoch": e} for s, c, e, p in results],
    )
    write_json(dest / "test.json", {"group": z.group.to_numpy(), "pred": out})


def main():
    import torch

    init_gpu()
    for key, d, z in scenarios("pilot"):
        dest = output("pilot", key, "limited")
        dest.mkdir(exist_ok=True, parents=True)
        if (dest / "test.json").exists():
            continue
        st = time.monotonic()
        job(d, z, dest)
        print(
            key,
            round(time.monotonic() - st, 1),
            "s",
            torch.cuda.max_memory_allocated() // 2**20,
            "MiB",
        )
    d, ps = collect("pilot", ["limited"])
    print(report_cv(RES / "pilot" / "limited", arrays(d)[1], ps).to_string(index=False))


if __name__ == "__main__":
    main()
