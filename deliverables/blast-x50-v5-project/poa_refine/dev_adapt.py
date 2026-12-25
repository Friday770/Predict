"""Fit and evaluate many locally weighted regressions together with PyTorch."""

import argparse
import os
import time

import numpy as np
import pandas as pd

from poa_typical.base import csv, index, write
from src.select_gpu import choose

from .adapt import FAMILIES, KEYS, configs, inputs, predict
from .batch import forward
from .development import DEV
from .screen import prepare, smooth


def pack(check):
    m = sum(len(q) for q, *_ in check)
    width = max((q[:, None, 6] == x[None, :, 6]).sum(1).max() for q, x, *_ in check)
    f = np.zeros((m, width, 19))
    ok = np.zeros((m, width), bool)
    j = 0
    for q, x, n, labels, fb in check:
        pieces = inputs(x, q, n)
        for row in range(len(q)):
            use = x[:, 6] == q[row, 6]
            count = use.sum()
            f[j, :count, :13] = pieces[row, use]
            f[j, :count, 13:] = np.log(labels[use])
            ok[j, :count] = True
            j += 1
    return f, ok


def eval_tensor(params, packed, ok, fallback):
    import torch

    (
        xb,
        pf,
        s,
        h,
        b,
        t,
        boost,
        rep,
        power,
        ap,
        ax,
        es,
        eh,
        et,
        zs,
        zh,
        zt,
        zp,
        ridge,
        bound,
        linear,
        label,
        _tau,
    ) = params[:, :, None, None].unbind(1)
    dx, dp, ds, dh, db, dt, match, nlog, lp, lx, ls, lh, lt = packed[:13, None].unbind(
        0
    )
    d = dx * xb + dp * pf + ds * s + dh * h + db * b + dt * t
    logit = -power * torch.log1p(d) + boost * match + rep * nlog
    w = torch.softmax(torch.where(ok, logit, -1.0e6), 2)
    a = (
        packed[13 + label[:, 0, 0].long()]
        + ap * lp
        - ax * lx
        - es * ls
        - eh * lh
        - et * lt
    )
    z = torch.expm1((zs * ls + zh * lh + zt * lt + zp * lp).clip(-4.0, 4.0))
    m = (w * z).sum(2, keepdims=True)
    c = z - m
    gain = -c * m / ((w * c * c).sum(2, keepdims=True) + ridge)
    l = (w * a).sum(2, keepdims=True)
    pl = torch.exp(l + (w * gain * a).sum(2, keepdims=True).clamp(-bound, bound))
    v = torch.exp(a)
    centre = (w * v).sum(2, keepdims=True)
    pp = (centre + (w * gain * v).sum(2, keepdims=True)).clamp(
        centre * torch.exp(-bound), centre * torch.exp(bound)
    )
    y = pl + (pp - pl) * linear
    return torch.where(ok.any(1), y[:, :, 0], fallback)


def GPU():
    card = choose()
    os.environ["CUDA_VISIBLE_DEVICES"] = "" if card is None else str(card)
    import torch

    torch.set_num_threads(4)
    device = "cuda" if card is not None else "cpu"
    return torch, device, card


def run(order, batch):
    start = time.monotonic()
    z, _, _, seg, check = prepare()
    f, ok = pack(check)
    torch, dev, card = GPU()

    def tensor(a):
        return torch.tensor(np.asarray(a), dtype=torch.float32, device=dev)

    u = tensor(f.transpose(2, 0, 1)).contiguous()
    mask = torch.as_tensor(ok, device=dev)
    truth = tensor(z.truth)
    raw = tensor(z.y)
    tree = tensor(z.soft_tree)
    actual = tensor(z.raw_tree)
    ops = [
        (
            torch.as_tensor(np.vstack([j[0] for j in s]), device=dev),
            tensor(np.vstack([j[1] for j in s])),
        )
        for s in seg.values()
    ]
    scores = []
    for mode in FAMILIES:
        designs = configs(order, mode)
        parts = []
        for i in range(0, len(designs), batch):
            cfg = designs[i : i + batch]
            val = eval_tensor(tensor(cfg), u, mask, actual)
            joint = smooth(ops, val)
            blend = (
                tensor(cfg[:, 22, None]) * val + (1 - tensor(cfg[:, 22, None])) * tree
            )
            merged = smooth(ops, blend)
            if i == 0:
                cpu = []
                chk = []
                for q, x, n, y, fb in check:
                    a = predict(x, n, y, q, cfg[:1])[:, 0]
                    a = np.where((q[:, None, 6] == x[None, :, 6]).any(1), a, fb)
                    cpu.extend(a)
                    chk.extend(forward(q, a))
                np.testing.assert_allclose(val[0].cpu().numpy(), cpu, atol=1e-5, rtol=0)
                np.testing.assert_allclose(
                    joint[0].cpu().numpy(), chk, atol=1e-5, rtol=0
                )
            errors = [
                val - truth,
                joint - truth,
                val - raw,
                blend - truth,
                merged - truth,
            ]
            result = torch.stack(
                [
                    v
                    for a in errors
                    for v in [a.square().mean(1).sqrt(), a.abs().mean(1)]
                ],
                dim=1,
            )
            parts.append(result.cpu().numpy())
        score = pd.DataFrame(designs, columns=KEYS)
        score["mode"] = mode
        score["candidate"] = np.arange(len(score))
        score[
            [
                "one",
                "one_mae",
                "joint",
                "joint_mae",
                "raw",
                "raw_mae",
                "blend",
                "blend_mae",
                "merged",
                "merged_mae",
            ]
        ] = np.vstack(parts)
        scores.append(score)
        print(mode, len(designs), round(time.monotonic() - start, 1), "seconds")
        for m in ["one", "joint", "blend", "merged"]:
            print(m, score.nsmallest(1, m).round(5).to_string(index=False))
    scores = pd.concat(scores, ignore_index=True)
    csv(scores, DEV / "adapt.csv.gz")
    write(
        DEV / "adapt.json",
        {
            "device": dev,
            "card": card,
            "hardware": torch.cuda.get_device_name() if card is not None else "CPU",
            "n": len(scores),
            "max_mib": torch.cuda.max_memory_allocated() / 2**20
            if card is not None
            else 0,
            "seconds": time.monotonic() - start,
            "training_groups": index()["fixed"][0],
            "rows": len(z),
            "power": order,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--power", type=int, default=16)
    p.add_argument("--batch", type=int, default=256)
    o = p.parse_args()
    run(o.power, o.batch)
