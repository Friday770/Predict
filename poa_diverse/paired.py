"""Reweight intact clusters over all 40 repetitions, including every raw replicate."""

import os
from unittest.mock import patch

import numpy as np
import pandas as pd

from comparison_v4 import paired
from poa_refine.resampling import DRAWS, SEED
from poa_typical.base import csv, write
from src.select_gpu import choose

from .score import MODELS
from .verify import SCORES, SELECTED


def check_delta(d, kind):
    z = (
        pd.read_csv(SCORES / (kind + "_metrics.csv"))
        .query('scope=="all40" and role=="test"')
        .set_index(["target", "method"])
    )

    def value(row, method):
        if row.metric == "absolute_calibration_error80":
            return abs(z.loc[(row.target, method), "picp80"] - 0.8)
        return z.loc[(row.target, method), row.metric]

    for r in d.itertuples():
        assert r.method == SELECTED and r.control != SELECTED
        assert abs(value(r, SELECTED) - value(r, r.control) - r.delta) < 1e-11
    assert not d.duplicated(["target", "control", "unit", "metric"]).any()
    assert d.draws.min() > 49000 and d.draws.max() <= DRAWS
    csv(d, SCORES / (kind + "_paired.csv"))


def run():
    assert __debug__
    card = choose()
    os.environ["CUDA_VISIBLE_DEVICES"] = "" if card is None else str(card)
    import torch

    torch.set_num_threads(1)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print("Paired resampling", dev, card, flush=True)
    pt = pd.read_csv(SCORES / "point_cases.csv.gz").rename(columns={SELECTED: "batch"})
    q = pd.read_csv(SCORES / "interval_cases.csv.gz", keep_default_na=False).replace(
        {"method": {SELECTED: "batch"}}
    )
    pt = pt[pt.task != "fixed"]
    q = q[q.task != "fixed"]
    assert len(pt) == 3920 and len(q) == (3920 + 4400) * 9
    a, b = [], []
    seeds = {}
    names = ["batch", *MODELS[1:]]
    for ui, unit in enumerate(["group", "source", "e_gpa"]):
        n = pt[unit].nunique()
        assert n == q[unit].nunique()
        seeds[unit] = SEED + 400 + ui
        rng = np.random.default_rng(seeds[unit])
        w = rng.multinomial(n, np.full(n, 1 / n), size=DRAWS)
        weights = torch.as_tensor(
            np.vstack([np.ones((1, n)), w]), device=dev, dtype=torch.float64
        )
        desc = {"scope": "all40", "unit": unit, "clusters": n}
        with patch.object(paired, "view", lambda mode: names):
            a.extend(paired.point(pt, unit, weights, torch, dev, "ablate", desc))
        b.extend(paired.interval(q, unit, weights, torch, dev, desc))
        print(unit, n, flush=True)
    # Use selected minus control throughout, also for the historical interval routine.
    p = pd.DataFrame(a).replace({"method": {"batch": SELECTED}})
    f = pd.DataFrame(b)
    f = f[f.control.eq("batch")].copy()
    f["control"] = f.method
    f["method"] = SELECTED
    f[["p025", "median", "p975", "delta"]] = -f[
        ["p975", "median", "p025", "delta"]
    ].to_numpy()
    check_delta(p, "point")
    check_delta(f, "interval")
    write(
        SCORES / "resample.json",
        {
            "direction": "poa_diverse minus control",
            "device": dev,
            "card": card if dev == "cuda" else None,
            "hardware": torch.cuda.get_device_name() if dev == "cuda" else "cpu",
            "draws": DRAWS,
            "seeds": seeds,
            "point_rows": len(p),
            "interval_rows": len(f),
        },
    )
    print(
        p.query(
            'unit=="source" and target=="typical" and metric=="rmse" and control in ["original_batch","poa","joint_v2_material_raw"]'
        ).to_string(index=False)
    )


if __name__ == "__main__":
    run()
