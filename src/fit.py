"""Fit the frozen recipe, saving separate models for audit and deployment."""

import argparse
import hashlib
import os
import time

import numpy as np
import torch

from common import MODELS, RES, arrays, features, load, scores, write_json
from prepare import FIELDS
from recipe import PARAMETERS, learn, save_checked, verify_inputs
from weighted import predict


def device_setup(cpu=False):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    if cpu or not torch.cuda.is_available():
        print("CPU, float32")
        return "cpu"
    torch.cuda.set_per_process_memory_fraction(0.15, 0)
    print(
        "CUDA_VISIBLE_DEVICES",
        os.environ.get("CUDA_VISIBLE_DEVICES"),
        torch.cuda.get_device_properties(0),
    )
    return "cuda"


def fit_model(stage, device):
    verify_inputs()
    start = time.perf_counter()
    d = load(dev=stage == "heldout")
    dest = RES / "evaluation" / stage
    dest.mkdir(exist_ok=True, parents=True)
    model, inner, h = learn(d, device)
    file = MODELS / ("holdout_78.npz" if stage == "heldout" else "blast_x50.npz")
    save_checked(file, model)
    np.savez_compressed(
        dest / "inner.npz", pred=inner, iteration_best=h, group=d.group.to_numpy()
    )
    meta = {
        "name": file.name,
        "train_groups": len(d),
        "recipe": PARAMETERS,
        "mean_repeat_exponent": float(model["q"][:, 7].mean()),
        "fit_seconds": time.perf_counter() - start,
        "sha256": hashlib.sha256(file.read_bytes()).hexdigest(),
        "device": os.environ.get("CUDA_VISIBLE_DEVICES", "")
        if device == "cuda"
        else "cpu",
        "peak_mib": torch.cuda.max_memory_allocated() // 2**20
        if device == "cuda"
        else 0,
    }
    print(stage, meta)
    write_json(file.with_suffix(".json"), meta)
    if stage == "heldout":
        from bench import base

        # Evaluate once after prediction model and search settings are saved.
        full = load(False)
        z = full[full.split == "test"]
        assert not set(d.group).intersection(z.group)
        assert len(z) == 20 and len(d) == 78
        xz = z[FIELDS].to_numpy(float)
        p = predict(model, xz)
        x, y = arrays(d)
        paper = base("paper").fit(features(x, "phys"), y)
        other = paper.predict(features(xz, "phys"))
        paper.save_model(str(MODELS / "paper_78.ubj"))
        tab = z[["group", "members", "source", "n", "cluster", *FIELDS, "x50_m"]].copy()
        tab["predicted_m"] = p
        tab["error_m"] = p - tab.x50_m
        tab["absolute_error_m"] = tab.error_m.abs()
        tab["paper_m"] = other
        tab.to_csv(dest / "predictions.csv", index=False)
        sums = {"selected": scores(tab.x50_m, p), "paper": scores(tab.x50_m, other)}
        write_json(dest / "metrics.json", sums)
        print("Holdout", sums)
    elif stage == "final":
        from bench import base

        x, y = arrays(d)
        paper = base("paper").fit(features(x, "phys"), y)
        paper.save_model(str(MODELS / "paper_98.ubj"))
    else:
        raise ValueError(stage)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["heldout", "final", "both"], default="both")
    ap.add_argument("--cpu", action="store_true")
    opts = ap.parse_args()
    device = device_setup(opts.cpu)
    for stage in ["heldout", "final"] if opts.stage == "both" else [opts.stage]:
        fit_model(stage, device)
