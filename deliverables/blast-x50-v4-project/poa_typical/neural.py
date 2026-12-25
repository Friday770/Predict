"""GPU batched tanh BPNN for Table 3. Only the 240 queried scores reach POA."""

import argparse
import itertools
import time

import numpy as np
import pandas as pd

from .base import (
    OUT,
    SEED,
    csv,
    data,
    digest,
    group,
    index,
    inner,
    parts,
    sample,
    transform,
    write,
)
from .pelican import BUDGET, params, search

SPACE = {
    "width": [4, 8, 12, 16, 24, 32],
    "step_size": [0.002, 0.005, 0.01, 0.02, 0.04],
    "l2": [0.0, 0.0003, 0.001, 0.01, 0.03],
    "epochs": [40, 80, 160, 320],
}
WARM = np.array(
    [[0, 3, 0, 1], [1, 2, 2, 2], [2, 4, 3, 0], [3, 2, 3, 2], [4, 1, 1, 3], [5, 0, 4, 3]]
)
DEST = OUT / "point" / "bp"
INIT = 9941


def setup(a, b, z):
    _, target = sample(a)
    X = z[a]
    xm = X.mean(0)
    sd = X.std(0)
    sd[sd < 1.0e-9] = 1.0
    ym = target.mean()
    ys = max(1.0e-6, target.std())
    return ((X - xm) / sd, (target - ym) / ys, (z[b] - xm) / sd, ym, ys)


def pack(sets):
    m = max(len(i[0]) for i in sets)
    n = max(len(i[2]) for i in sets)
    x = np.zeros((len(sets), m, 6))
    y = np.zeros((len(sets), m, 1))
    weight = np.zeros_like(y)
    q = np.zeros((len(sets), n, 6))
    means = []
    scales = []
    for i, (a, b, c, d, e) in enumerate(sets):
        x[i, : len(a)] = a
        y[i, : len(a), 0] = b
        q[i, : len(c)] = c
        weight[i, : len(a), 0] = 1.0 / len(a)
        means.append(d)
        scales.append(e)
    return x, y, weight, q, np.array(means), np.array(scales)


def train(sets, grid, steps, device):
    """Full-batch backpropagation, Adam. Independent weights and standardization per fold."""
    import torch

    x, y, w, q, mean, std = pack(sets)
    h0 = max(SPACE["width"])
    widths, lr, l2 = map(np.array, zip(*grid))
    rng = np.random.default_rng(INIT)
    start = (rng.uniform(-1, 1, (1, 6, h0)), rng.uniform(-1, 1, (1, h0, 1)))
    mask = np.arange(h0)[None, :] < widths[:, None]
    w1 = start[0] * mask[:, None, :] * np.sqrt(6 / (6 + widths[:, None, None]))
    w2 = start[1] * mask[:, :, None] * np.sqrt(6 / (1 + widths[:, None, None]))

    def tt(v):
        return torch.as_tensor(v, device=device, dtype=torch.float64)

    def folds(a):
        return tt(a).repeat(len(grid), 1, 1)

    def cfg(a):
        return tt(a).repeat_interleave(len(sets), 0)

    X, Y, W, Q = map(folds, [x, y, w, q])
    A, C = cfg(w1), cfg(w2)
    B = A[:, :1].clone().zero_()
    D = C[:, :1].clone().zero_()
    rate, decay = cfg(lr[:, None, None]), cfg(l2[:, None, None])
    weights = [A, B, C, D]
    first = [torch.zeros_like(a) for a in weights]
    second = [torch.zeros_like(a) for a in weights]
    results = []
    with torch.inference_mode():
        for step in range(1, max(steps) + 1):
            h = torch.bmm(X, A).add_(B).tanh_()
            error = (torch.bmm(h, C) + D - Y) * W
            hidden = torch.bmm(error, C.transpose(1, 2)) * (1.0 - h.square())
            gradients = [
                torch.bmm(X.transpose(1, 2), hidden) + decay * A,
                hidden.sum(1, keepdim=True),
                torch.bmm(h.transpose(1, 2), error) + decay * C,
                error.sum(1, keepdim=True),
            ]
            gain = rate / (1.0 - 0.9**step)
            inv = (1.0 - 0.999**step) ** (-0.5)
            for i, g in enumerate(gradients):
                first[i].lerp_(g, 0.1)
                second[i].mul_(0.999).addcmul_(g, g, value=0.001)
                weights[i].addcdiv_(
                    first[i] * gain, second[i].sqrt().mul_(inv).add_(1e-8), value=-1.0
                )
            if step in steps:
                val = torch.bmm((torch.bmm(Q, A) + B).tanh_(), C) + D
                results.append(val.view(len(grid), len(sets), -1))
    p = torch.stack(results, 1).cpu().numpy()
    return p * std[None, None, :, None] + mean[None, None, :, None]


def loss(pred, windows):
    a = np.zeros((len(pred), 3))
    n = np.zeros(3)
    for j, (r, _, _, v) in enumerate(windows):
        y = sample(v)[1]
        a[:, r] += np.square(pred[:, j, : len(v)] - y).sum(1)
        n[r] += len(v)
    return np.sqrt(a / n)


def solve(task, device, redo):
    folder = DEST / task
    folder.mkdir(exist_ok=True, parents=True)
    if (folder / "best.json").exists() and not redo:
        return
    start = time.monotonic()
    t, _v = index()[task]
    z = transform(data()[2])
    sets = list(inner(t))
    dataset = [setup(a, b, z) for _, _, a, b in sets]
    grid = list(itertools.product(SPACE["width"], SPACE["step_size"], SPACE["l2"]))
    scores = train(dataset, grid, SPACE["epochs"], device)
    preds = scores.reshape(-1, *scores.shape[-2:])
    tab = loss(preds, sets)
    # Score access by discrete tuple only. No sorting or inspection before POA.
    lookup = {tuple(p): j for j, p in enumerate(itertools.product(*SPACE.values()))}
    steps = search(lambda d: tab[lookup[tuple(d.values())]], SPACE, SEED, WARM)
    tr = pd.DataFrame(steps)
    tr.insert(0, "step", np.arange(1, BUDGET + 1))
    tr["best"] = tr.objective.cummin()
    csv(tr, folder / "trace.csv")
    best = min(steps, key=lambda r: r["objective"])
    p = params(SPACE, best["code"])
    opt = [(p["width"], p["step_size"], p["l2"])]
    # Replay independently in double precision on the CPU.
    rep = train(dataset, opt, [p["epochs"]], "cpu")[0, 0]
    err = float(abs(rep - preds[best["code"]]).max())
    assert err < 1e-7, err
    cases = pd.concat(
        [
            pd.DataFrame(
                {
                    "group": b,
                    "repeat": r,
                    "fold": k,
                    "reference": sample(b)[1],
                    "prediction": rep[j, : len(b)],
                }
            )
            for j, (r, k, _, b) in enumerate(sets)
        ],
        ignore_index=True,
    )
    csv(cases, folder / "inner.csv")
    ids = np.arange(len(z))
    pred = train([setup(t, ids, z)], opt, [p["epochs"]], device)[0, 0, 0]
    csv(
        pd.DataFrame(
            {
                "group": ids,
                "role": np.where(np.isin(ids, t), "train", "test"),
                "prediction": pred,
            }
        ),
        folder / "pred.csv",
    )
    write(
        folder / "best.json",
        {
            "task": task,
            "method": "bp",
            "suite": group(task),
            "budget": BUDGET,
            "seed": SEED,
            "inner_group_ids": t,
            "train_N": len(t),
            "code": best["code"],
            "objective": best["objective"],
            "step": steps.index(best) + 1,
            "params": p,
            "calls": tr.calls.iloc[-1],
            "rescues": (tr.phase == "rescue").sum(),
            "training_seconds": time.monotonic() - start,
            "trace_sha256": digest(folder / "trace.csv"),
            "device": device,
            "replay_max_delta": err,
            "trajectories": len(grid) * 15,
            "available": len(tab),
        },
    )
    print(
        task,
        p,
        "inner",
        round(best["objective"], 6),
        "CPU max delta",
        err,
        "elapsed",
        round(time.monotonic() - start, 2),
    )


def main():
    import os

    from src.select_gpu import choose

    pa = argparse.ArgumentParser()
    pa.add_argument("--suites", nargs="+", default=["fixed", "cv"])
    pa.add_argument("--redo", action="store_true")
    args = pa.parse_args()
    if (
        not args.redo
        and (DEST / "config.json").exists()
        and all(
            (DEST / name / "best.json").exists()
            for suite in args.suites
            for name, _, _ in parts(suite)
        )
    ):
        print(
            "All requested BPNN models are cached. Original device metadata retained."
        )
        return
    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        gpu = choose()
        os.environ["CUDA_VISIBLE_DEVICES"] = "" if gpu is None else str(gpu)
    import torch

    torch.set_num_threads(1)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    meta = {
        "space": SPACE,
        "warm": WARM,
        "seed": INIT,
        "device": device,
        "visible": os.getenv("CUDA_VISIBLE_DEVICES"),
        "name": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
        "version": torch.__version__,
    }
    print(meta)
    for suite in args.suites:
        for task, _, _ in parts(suite):
            solve(task, device, args.redo)
    meta["max_mib"] = (
        torch.cuda.max_memory_allocated() / 2**20 if device == "cuda" else 0
    )
    write(DEST / "config.json", meta)
    print(meta)


if __name__ == "__main__":
    main()
