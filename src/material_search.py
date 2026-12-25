"""Fold-local exact search over the two-parameter prediction surface."""

import argparse
import hashlib
import os
from collections import defaultdict
from time import monotonic

import numpy as np
import torch

from common import load, write_json
from fit import device_setup
from material_basis import RHO, TMP, code_hash
from material_cache import DEST, REPS, plans
from recipe import verify_inputs

PEN = 0.003


def surface(pred, y, device):
    q = torch.tensor(pred, dtype=torch.float64, device=device)
    targets = torch.tensor(y, dtype=q.dtype, device=device).repeat(1, REPS)
    s = torch.linspace(0.0, 1.0, len(RHO), dtype=q.dtype, device=device)
    diff = q[:, 1] - q[:, 0]
    base = q[:, 0] - targets[:, None, :]
    err = base[:, :, None, :] + diff[:, :, None, :] * s[None, None, :, None]
    raw = 0.8 * err.square().mean(3).sqrt() + 0.2 * err.abs().mean(3)
    return raw.cpu().numpy()


def run(device, batch):
    verify_inputs()
    d = load(False)
    stamp = code_hash()
    jobs = plans(d)
    tasks = defaultdict(list)
    for i, (_, _, _, t, _) in enumerate(jobs):
        tasks[len(t)].append(i)
    z = np.empty((len(jobs), len(RHO), len(RHO)))
    start = monotonic()
    for n, ids in tasks.items():
        for j in range(0, len(ids), batch):
            sel = ids[j : j + batch]
            blocks = []
            y = []
            for i in sel:
                cache = DEST / "cache" / f"{i:03}.npz"
                key = hashlib.sha256(stamp.encode() + cache.read_bytes()).hexdigest()
                with np.load(TMP / f"{i:03}.npz") as f:
                    assert f["key"] == key
                    blocks.append(f["p"].reshape(2, len(RHO), -1))
                y.append(d.x50_m.to_numpy()[jobs[i][3]])
            a = np.array(blocks)
            y = np.array(y)
            obj = surface(a, y, device)
            for ir, il in [(0, 0), (65, 0), (100, 100), (26, 84)]:
                er = (
                    a[:, 0, ir]
                    + il / 100 * (a[:, 1, ir] - a[:, 0, ir])
                    - np.tile(y, REPS)
                )
                comp = 0.8 * np.sqrt((er**2).mean(1)) + 0.2 * np.abs(er).mean(1)
                np.testing.assert_allclose(obj[:, ir, il], comp, atol=1e-11, rtol=0)
            z[sel] = obj
        print(
            "training size",
            n,
            "tasks",
            len(ids),
            "elapsed",
            round(monotonic() - start, 2),
        )
    assert np.isfinite(z).all()
    np.savez_compressed(DEST / "surface.npz", loss=z, grid=RHO)
    write_json(
        DEST / "parameters.json",
        {
            "device": device,
            "gpu": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
            "points_per_fold": len(RHO) ** 2,
            "tasks": len(jobs),
            "penalty": PEN,
            "code": stamp,
            "peak_MiB": torch.cuda.max_memory_allocated() // 2**20
            if device == "cuda"
            else 0,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--batch", type=int, default=8)
    args = p.parse_args()
    device = device_setup(args.cpu)
    run(device, args.batch if device == "cuda" else 1)
