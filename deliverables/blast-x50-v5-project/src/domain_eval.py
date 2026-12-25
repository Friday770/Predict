"""Use separate transfer estimators only when elasticity is new to training."""

import argparse
import os

import numpy as np
import pandas as pd
import torch

from bench import base
from common import arrays, features, load, write_json
from domain_train import (
    KEYS,
    all_masks,
    candidate_predictions,
    options,
    selection,
    solve,
)
from extra_folds import OUT, save_results
from fit import device_setup
from material_cache import DEST as PREV
from material_cache import plans
from recipe import PRIOR, verify_inputs
from src.domain import PRIORS, RIDGES, power_model, switch
from src.material_smooth import blended
from weighted import CENTER, training

DEST = OUT / "domain"


def generate(d, jobs, device):
    # Batch masks to evaluate the same programs concurrently on CUDA. All
    # weighted statistics exclude outer tests and the corresponding inner E.
    x, y = arrays(d)
    for a in range(0, len(jobs), 32):
        batch = jobs[a : a + 32]
        inputs = []
        for _, _, _, t, v in batch:
            m = all_masks(x[t])
            expanded = np.zeros((len(m), len(d)), bool)
            expanded[:, t] = m
            assert not expanded[:, v].any()
            inputs.append(expanded)
        coeffs = solve(x, y, np.vstack(inputs), device)
        offset = 0
        for i, q in enumerate(inputs):
            p = coeffs[offset : offset + len(q)]
            if i == 0:
                t = batch[i][3]
                c = solve(x[t], y[t], all_masks(x[t]), "cpu")
                np.testing.assert_allclose(p, c, atol=1e-10, rtol=0)
            offset += len(q)
            yield p
        assert offset == len(coeffs)


def smooth_estimate(x, y, n, query, part, par, training_domain):
    known = np.isin(query[:, 6], x[:, 6])
    if known.all():
        return part.continuous.to_numpy()
    m = training(x, y, n, CENTER, PRIOR)
    tree = base("paper").fit(features(x, "phys"), y)

    def function(v):
        return tree.predict(features(v, "phys")).astype(float)

    def anchors(v):
        return blended(m, v, function, par["rho"], par["lambda"])

    p = switch(x[:, 6], query, training_domain, anchors, True)
    np.testing.assert_allclose(
        p[known], part.continuous.to_numpy()[known], atol=1e-10, rtol=0
    )
    return p


def main(device):
    verify_inputs()
    DEST.mkdir(exist_ok=True, parents=True)
    d = load(False)
    x, y = arrays(d)
    n = d.n.to_numpy()
    jobs = plans(d)
    parts = {
        i: g.copy().sort_values("group")
        for i, g in pd.read_csv(PREV / "predictions.csv").groupby("split_id")
    }
    par = (
        pd.read_csv(PREV / "selected.csv")
        .query("model=='material'")
        .set_index("split_id")
    )
    reports = []
    losses = []
    tables = []
    all_coef = []
    for i, (case, p) in enumerate(zip(jobs, generate(d, jobs, device), strict=True)):
        suite, _, _, t, v = case
        sets, pooled, balanced = options(x[t], y[t], p)
        losses.append(np.stack([pooled, balanced]))
        all_coef.append(p[0])
        reports.append(
            {
                "split_id": i,
                "suite": suite,
                "best_loss": pooled.min(),
                "top10": "|".join(map(str, sets["top10"])),
                "balanced": "|".join(map(str, sets["balanced"])),
            }
        )
        top10 = selection(p[0], sets["top10"])
        if suite == "full":
            write_json(DEST / "full.json", top10)
            continue
        out = parts[i][
            [
                "group",
                "members",
                "n",
                "source",
                "x50_m",
                "suite",
                "repeat",
                "split_id",
                "local",
                "xgb",
                "material",
                "continuous",
            ]
        ].copy()
        np.testing.assert_array_equal(v, out.group)
        pred = candidate_predictions(p[0], x[v])
        observed = np.isin(x[v, 6], x[t, 6])
        out["seen_e"] = observed
        np.testing.assert_allclose(
            pred[:, sets["top10"]].mean(1), power_model(x[v], top10)
        )
        for tag, selected in sets.items():
            pair = pred[:, selected].mean(1)
            out[tag] = np.where(observed, out.material, pair)
        out["mix"] = (out.material + out.top10) / 2
        out["smooth_top10"] = smooth_estimate(
            x[t], y[t], n[t], x[v], out, par.loc[i], top10
        )
        tables.append(out)
    names = list(sets) + [
        "mix",
        "smooth_top10",
        "local",
        "xgb",
        "material",
        "continuous",
    ]
    table = save_results(DEST, pd.concat(tables), names)
    pd.DataFrame(reports).to_csv(DEST / "selected.csv", index=False)
    pd.DataFrame(
        [
            {"id": j, "equal_e": a, "penalty": RIDGES[b], "prior": c, "limited": u}
            for j, (a, b, c, u) in enumerate(KEYS)
        ]
    ).to_csv(DEST / "grid.csv", index=False)
    np.savez_compressed(DEST / "search.npz", loss=losses, coef=all_coef)
    write_json(
        DEST / "configuration.json",
        {
            "priors": PRIORS,
            "training_tasks": len(jobs),
            "candidates": len(KEYS),
            "device": device,
            "gpu": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
            "peak_MiB": torch.cuda.max_memory_allocated() // 2**20
            if device == "cuda"
            else 0,
        },
    )
    print(
        table.query("unit=='condition' and suite in ['unseen_e','prefix']")
        .round(6)
        .to_string(index=False)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--cpu", action="store_true")
    main(device_setup(p.parse_args().cpu))
