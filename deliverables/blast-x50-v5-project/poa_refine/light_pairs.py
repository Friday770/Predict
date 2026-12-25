"""Matched empirical resampling for the mild target, including raw-value controls."""

import os
from time import monotonic

import numpy as np
import pandas as pd

from poa_typical.base import csv, data, write
from src.select_gpu import choose

from .light_score import PATH
from .resampling import DRAWS, SEED, base_arrays, numerics
from .review import views

PAIRS = [
    ("lightmat", "pre_capmat"),
    ("lightmat", "v2_material_raw"),
    ("lightmat", "capmat"),
    ("lightmat", "batch"),
    ("lightorder", "guarded"),
    ("caporder", "guarded"),
    ("caporder", "batch"),
    ("lightblend", "lightmat"),
    ("capblend", "capmat"),
    ("capmat", "batch"),
    ("batch", "poa"),
]
NAMES = list(dict.fromkeys(k for pair in PAIRS for k in pair))


def run():
    begin = monotonic()
    df = pd.read_csv(PATH / "predictions.csv.gz")
    actual = data()[0][["group", "x50_m"]]
    card = choose()
    os.environ["CUDA_VISIBLE_DEVICES"] = "" if card is None else str(card)
    import torch

    torch.set_num_threads(2)
    device = "cpu" if card is None else "cuda"
    verified = pd.read_csv(PATH / "metrics.csv").set_index(
        ["scope", "role", "target", "method"]
    )
    scopes = [
        "fixed",
        "cv3",
        "cv20",
        "fresh20",
        "balanced",
        "near",
        "source",
        "elastic",
        "ward",
    ]
    rows = []
    for scope, role, frame in views(df):
        if role != "test":
            continue
        code = scopes.index(scope)
        for j, unit in enumerate(["group", "source", "e_gpa"]):
            n = frame[unit].nunique()
            rng = np.random.default_rng(SEED + code * 100 + j)
            draws = rng.multinomial(n, np.full(n, 1 / n), size=DRAWS)
            w = torch.tensor(
                np.vstack([np.ones((1, n)), draws]), device=device, dtype=torch.float64
            )
            for name, target in [
                ("typical", "typical"),
                ("light", "light"),
                ("mean", "y"),
                ("event", "x50_m"),
            ]:
                z = frame if name != "event" else frame.merge(actual, on="group")
                base = base_arrays(z, target, unit, NAMES)
                values = numerics(base, w, torch, device)
                for i, m in enumerate(NAMES):
                    ref = verified.loc[(scope, role, name, m)]
                    np.testing.assert_allclose(
                        values[0, i], [ref.rmse, ref.mae, ref.r2], rtol=0, atol=2.0e-12
                    )
                # Direct re-evaluation of one multi-cluster resample.
                k = pd.factorize(z[unit], sort=True)[0]
                sample = z.iloc[np.repeat(np.arange(len(z)), draws[10][k])]
                errors = sample.lightmat - sample[target]
                np.testing.assert_allclose(
                    values[11, NAMES.index("lightmat"), :2],
                    [(errors**2).mean() ** 0.5, errors.abs().mean()],
                    atol=2.0e-12,
                    rtol=0,
                )
                for left, right in PAIRS:
                    contrast = (
                        values[:, NAMES.index(left)] - values[:, NAMES.index(right)]
                    )
                    for i, measure in enumerate(["rmse", "mae", "r2"]):
                        a = contrast[1:, i]
                        a = a[np.isfinite(a)]
                        lo, mid, hi = np.quantile(a, [0.025, 0.50, 0.975])
                        rows.append(
                            {
                                "scope": scope,
                                "target": name,
                                "unit": unit,
                                "clusters": n,
                                "draws": len(a),
                                "method": left,
                                "control": right,
                                "metric": measure,
                                "delta": contrast[0, i],
                                "p025": lo,
                                "median": mid,
                                "p975": hi,
                                "better": (a > 0 if i == 2 else a < 0).mean(),
                            }
                        )
        print(scope, round(monotonic() - begin, 1))
    table = pd.DataFrame(rows)
    assert len(table) == len(scopes) * len(PAIRS) * 4 * 3 * 3
    csv(table, PATH / "paired.csv")
    write(
        PATH / "paired.json",
        {
            "seed": SEED,
            "requested": DRAWS,
            "card": card,
            "device": device,
            "hardware": torch.cuda.get_device_name() if card is not None else "CPU",
            "rows": len(table),
            "seconds": monotonic() - begin,
        },
    )
    print(
        table.query(
            "scope in ['cv20','fresh20'] and method=='lightmat' and unit=='e_gpa' and target=='light' and metric=='rmse'"
        )
        .round(7)
        .to_string(index=False)
    )


if __name__ == "__main__":
    run()
