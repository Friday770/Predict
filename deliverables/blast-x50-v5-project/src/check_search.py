"""Check the one-dimensional regularized inner optimum against a dense sweep."""

import argparse

import numpy as np
import pandas as pd
import torch

from common import MODELS, RES, cv, load
from evaluate import splits
from fit import device_setup
from recipe import PARAMETERS, PRIOR, verify_inputs
from swarm import gpu_function
from weighted import NDIM


def verify(d, rho, device):
    f, y = gpu_function(
        d, cv(len(d), PARAMETERS["reps"], PARAMETERS["cvseed"]), device, PRIOR
    )
    grid = np.r_[np.linspace(0, 1, 4097), rho]
    parts = []
    for values in np.array_split(grid, 9):
        q = np.zeros((len(values), NDIM))
        q[:, 7] = (values - 0.65) / 0.65
        w = torch.tensor(q, device=device, dtype=torch.float32)
        e = f(w) - y
        loss = (
            0.8 * e.square().mean(1).sqrt()
            + 0.2 * e.abs().mean(1)
            + PARAMETERS["penalty"] * w.square().mean(1)
        )
        parts.append(loss.cpu().numpy())
    scores = np.concatenate(parts)
    k = scores[:-1].argmin()
    return {
        "rho": rho,
        "rho_grid": float(grid[k]),
        "grid_loss": float(scores[k]),
        "pso_loss": float(scores[-1]),
        "gap_m": float(scores[-1] - scores[k]),
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cpu", action="store_true")
    a = ap.parse_args()
    verify_inputs()
    device = device_setup(a.cpu)
    d = load(False)
    results = []
    folds = pd.read_csv(RES / "evaluation" / "nested" / "folds.csv")
    for (r, k, t, v), row in zip(splits(d, "nested"), folds.itertuples()):
        assert row.repeat == r and row.fold == k
        results.append({"set": f"cv_{r}_{k}", **verify(d.iloc[t], row.rho, device)})
    for name, subset in [("holdout_78", load()), ("blast_x50", d)]:
        with np.load(MODELS / (name + ".npz"), allow_pickle=False) as model:
            results.append(
                {"set": name, **verify(subset, model["q"][:, 7].mean(), device)}
            )
    table = pd.DataFrame(results)
    print(table.describe().to_string())
    table.to_csv(RES / "evaluation" / "pso_check.csv", index=False)
