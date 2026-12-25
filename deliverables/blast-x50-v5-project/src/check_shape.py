"""Strict-response secondary comparison on the same resampling as the ensemble."""

import argparse
from time import monotonic

import numpy as np
import pandas as pd

from common import MODELS, arrays, load, scores, write_json
from ensemble import OUT, secondary_splits
from fit import device_setup
from recipe import PRIOR
from src.shape import shape_predict
from weighted import CENTER, training


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cpu", action="store_true")
    dev = device_setup(parser.parse_args().cpu)
    st = monotonic()
    data = load(False)
    frames = []
    worst = 0.0
    for i, (name, r, t, v) in enumerate(secondary_splits(data)):
        if not len(v):
            continue
        d = data.iloc[t]
        z = data.iloc[v]
        x, y = arrays(d)
        test = arrays(z)[0]
        m = training(x, y, d.n.to_numpy(), CENTER, PRIOR)
        pred = shape_predict(m, test, dev)
        if dev == "cuda":
            cpu = shape_predict(m, test, "cpu")
            worst = max(worst, float(abs(cpu - pred).max()))
            np.testing.assert_allclose(pred, cpu, rtol=1.0e-4, atol=2.0e-5)
            pred = cpu
        with np.load(OUT / "cache" / f"{i:03}.npz") as orig:
            np.testing.assert_array_equal(orig["t"], t)
            np.testing.assert_array_equal(orig["v"], v)
            global_hat = orig["outer_global"]
        frame = z[["group", "members", "x50_m"]].copy()
        frame["suite"] = name
        frame["repeat"] = r
        frame["monotone_local"] = pred
        frame["monotone_mix"] = (2 * pred + global_hat) / 3.0
        frames.append(frame)
        if i % 20 == 0:
            print(i, round(monotonic() - st, 1))
    p = pd.concat(frames, ignore_index=True)
    p.to_csv(OUT / "shape_oof.csv", index=False)
    results = []
    for name, a in p.groupby("suite"):
        for col in ["monotone_local", "monotone_mix"]:
            results.append(
                dict(
                    suite=name,
                    model=col,
                    **scores(a.x50_m.to_numpy(), a[col].to_numpy()),
                )
            )
    pd.DataFrame(results).to_csv(OUT / "shape_metrics.csv", index=False)
    print(pd.DataFrame(results).round(6).to_string(index=False))
    print("max CUDA vs CPU", worst)
    write_json(
        MODELS / "monotone.json",
        {
            "local_weight": 2 / 3,
            "global_weight": 1 / 3,
            "mesh": 33,
            "prior": PRIOR,
            "validation": "exploratory",
            "local_model": "blast_x50.npz",
            "global_model": "paper_98.ubj",
        },
    )


if __name__ == "__main__":
    main()
