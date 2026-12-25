"""Refit the two-scale grid on training records only, including on-site data."""

import argparse

import numpy as np

from bench import base
from common import MODELS, arrays, cv, features, load, write_json
from fit import device_setup
from material_basis import RHO
from material_cache import REPS
from material_eval import coordinates
from material_search import PEN, surface
from recipe import PRIOR, verify_inputs
from src.material import branches
from weighted import CENTER, training


def prediction_basis(df):
    x, y = arrays(df)
    n = df.n.to_numpy()
    assert df.group.is_unique and len(x) >= 5
    f = features(x, "phys")
    pred = np.full((2, len(RHO), REPS, len(x)), np.nan)
    for r, a, b in cv(len(x), REPS, 62911):
        assert not set(a) & set(b)
        tree = base("paper").fit(f[a], y[a])
        model = training(x[a], y[a], n[a], CENTER, PRIOR)
        pred[:, :, r, :][:, :, b] = branches(
            model, x[b], tree.predict(f[b]).astype(float), RHO
        )
    assert np.isfinite(pred).all()
    return pred.reshape(2, len(RHO), -1)


def refit_surface(df, device):
    y = arrays(df)[1]
    return surface(prediction_basis(df)[None], y[None], device)[0]


def fit_material(df, device, dest):
    loss = refit_surface(df, device)
    coordinates_by_model = coordinates(loss)
    params = {
        "training_groups": len(df),
        "suite": "exploratory",
        "inner_repeats": REPS,
        "folds": 5,
        "seed": 62911,
        "grid_points": len(RHO) ** 2,
        "penalty": PEN,
    }
    for name in ["material", "free_grid"]:
        i, j = coordinates_by_model[name]
        params[name] = {"rho": RHO[i], "blend": RHO[j]}
    write_json(dest, params)
    print("训练折内寻优完成", params)
    return loss


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description="拟合材料参数校准模型")
    cli.add_argument("--cpu", action="store_true")
    args = cli.parse_args()
    verify_inputs()
    MODELS.mkdir(exist_ok=True, parents=True)
    fit_material(load(False), device_setup(args.cpu), MODELS / "material.json")
