"""Paired empirical sensitivity ranges. Resample clusters, never refit or redraw splits."""

import os
import time
from argparse import ArgumentParser

import numpy as np
import pandas as pd

from poa_typical.base import csv, data, write
from src.select_gpu import choose

from .base import OUT

PAIRS = [
    ("batch", "poa"),
    ("batch", "mixed"),
    ("batch", "v2"),
    ("batch", "guarded"),
    ("batch", "flex"),
    ("batch", "joint_v2_material_raw"),
    ("batch", "joint_local_batch"),
    ("batch", "pre_batch"),
    ("batch", "wide_batch"),
    ("flex", "v2"),
    ("guarded", "poa"),
    ("mono", "poa"),
    ("mild", "poa"),
    ("stack", "batch"),
    ("equal", "stack"),
    ("joint_v2_material_raw", "v2"),
]
MODELS = list(dict.fromkeys(k for pair in PAIRS for k in pair))
SEED = 572401
DRAWS = 50000


def base_arrays(b, target, unit, models=None):
    models = MODELS if models is None else models
    idc, uniq = pd.factorize(b[unit], sort=True)
    y = b[target].to_numpy()
    err = b[models].to_numpy() - y[:, None]
    lines = np.column_stack([np.ones(len(b)), y, y * y, err * err, np.abs(err)])
    s = np.zeros((len(uniq), lines.shape[1]))
    np.add.at(s, idc, lines)
    return s


def numerics(s, weights, torch, dev):
    size = (s.shape[1] - 3) // 2
    assert s.shape[1] == 3 + 2 * size
    mat = weights @ torch.tensor(s, device=dev, dtype=torch.float64)
    n = mat[:, 0:1]
    mean = mat[:, 1:2] / n
    var = mat[:, 2:3] / n - mean * mean
    mse = mat[:, 3 : 3 + size] / n
    mae = mat[:, 3 + size :] / n
    r2 = torch.where(var > 1.0e-15, 1.0 - mse / var, torch.nan)
    return torch.stack([mse.sqrt(), mae, r2], -1).cpu().numpy()


def run(core=False):
    path = OUT / ("core" if core else "review")
    tab = pd.read_csv(path / "predictions.csv.gz")
    if "capmat" in tab:
        for pair in [
            ("capmat", "batch"),
            ("capmat", "poa"),
            ("capmat", "v2"),
            ("capmat", "capped"),
            ("caplocal", "capmat"),
            ("kriging", "capmat"),
            ("kriging_half", "capmat"),
            ("kriging_half", "batch"),
            ("equal", "batch"),
        ]:
            if set(pair).issubset(tab.columns) and pair not in PAIRS:
                PAIRS.append(pair)
                MODELS.extend(m for m in pair if m not in MODELS)
    tab = tab[tab.role.eq("test")]
    obs = data()[0][["group", "x50_m"]]
    situations = [
        ("fixed", tab.task.eq("fixed")),
        ("cv3", tab.task.str.match("cv_0[0-2]_")),
    ]
    if not core:
        situations.extend(
            (sup, tab.task.str.startswith(key + "_"))
            for sup, key in [
                ("cv20", "cv"),
                ("fresh20", "fresh"),
                ("balanced", "balanced"),
                ("near", "near"),
            ]
        )
    t = time.monotonic()
    card = choose()
    os.environ["CUDA_VISIBLE_DEVICES"] = "" if card is None else str(card)
    import torch

    torch.set_num_threads(2)
    dev = "cpu" if card is None else "cuda"
    output = []
    for si, (scope, mask) in enumerate(situations):
        b = tab.loc[mask]
        raw = b.merge(obs, on="group")
        for ui, unit in enumerate(["group", "source", "e_gpa"]):
            n = b[unit].nunique()
            rng = np.random.default_rng(SEED + 100 * si + ui)
            wt = rng.multinomial(n, np.full(n, 1 / n), size=DRAWS)
            w = torch.tensor(
                np.vstack([np.ones((1, n)), wt]), device=dev, dtype=torch.float64
            )
            for frame, form, key in [
                (b, "typical", "typical"),
                (b, "mean", "y"),
                (raw, "event", "x50_m"),
            ]:
                s = base_arrays(frame, key, unit)
                a = numerics(s, w, torch, dev)
                # Independent direct check of one random resample with repeated cluster labels.
                indices = pd.factorize(frame[unit], sort=True)[0]
                h = frame.iloc[np.repeat(np.arange(len(frame)), wt[1][indices])]
                err = h.batch - h[key]
                np.testing.assert_allclose(
                    a[2, MODELS.index("batch"), :2],
                    [(err**2).mean() ** 0.5, err.abs().mean()],
                    atol=1.0e-12,
                    rtol=0,
                )
                for kind, control in PAIRS:
                    contrast = a[:, MODELS.index(kind)] - a[:, MODELS.index(control)]
                    for j, m in enumerate(["rmse", "mae", "r2"]):
                        u = contrast[1:, j]
                        u = u[np.isfinite(u)]
                        lo, mid, hi = np.quantile(u, [0.025, 0.5, 0.975])
                        output.append(
                            {
                                "scope": scope,
                                "target": form,
                                "unit": unit,
                                "clusters": n,
                                "draws": len(u),
                                "method": kind,
                                "control": control,
                                "metric": m,
                                "delta": contrast[0, j],
                                "p025": lo,
                                "median": mid,
                                "p975": hi,
                                "better": ((u > 0) if m == "r2" else (u < 0)).mean(),
                            }
                        )
        print("resampled", scope, round(time.monotonic() - t, 2))
    df = pd.DataFrame(output)
    csv(df, path / "paired.csv")
    write(
        path / "paired.json",
        {
            "seed": SEED,
            "requested": DRAWS,
            "card": card,
            "device": dev,
            "hardware": torch.cuda.get_device_name() if card is not None else "CPU",
            "rows": len(df),
            "seconds": time.monotonic() - t,
        },
    )
    print(
        df[
            (df.unit == "e_gpa")
            & (df.method == "batch")
            & (df.target == "typical")
            & (df.control.isin(["poa", "mixed", "v2"]))
            & (df.metric == "rmse")
        ]
        .round(6)
        .to_string(index=False)
    )


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("--core", action="store_true")
    run(p.parse_args().core)
