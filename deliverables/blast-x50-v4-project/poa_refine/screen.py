"""A Sobol sensitivity screen on the 78 development conditions only. CPU or CUDA."""

import argparse
import os
import time

import numpy as np
import pandas as pd
from scipy.stats import qmc

from poa_typical.base import csv, data, index, write
from src.select_gpu import choose

from .base import arrays, develop
from .batch import forward, operators
from .development import DEV
from .local import local_prediction, pairwise, responses, trend_pairs

FIELDS = [
    "xb",
    "pf",
    "s",
    "h",
    "b",
    "t",
    "match",
    "rep",
    "power",
    "ap",
    "ax",
    "trend",
    "ridge",
    "bound",
    "linear",
    "label",
]
MODES = ["free", "geo", "mono"]


def sobol(d, mode):
    u = qmc.Sobol(len(FIELDS), seed=6721).random_base2(d)
    geom = 10 ** (-3 + u[:, 2:6] * 4)
    specs = np.column_stack(
        [
            10 ** (0.2 + 3.8 * u[:, 0]),
            10 ** (-1 + 3.2 * u[:, 1]),
            geom,
            4 * u[:, 6],
            u[:, 7],
            0.4 + 1.6 * u[:, 8],
            0.4 * u[:, 9],
            0.38 * u[:, 10],
            np.floor(10 * u[:, 11]),
            10 ** (-3 + 2.5 * u[:, 12]),
            0.12 + 0.65 * u[:, 13],
            u[:, 14],
            np.floor(6 * u[:, 15]),
        ]
    )
    if mode in ["geo", "mono"]:
        specs[:, 1] = 0.0
        specs[:, 11] = np.floor(4 * u[:, 11]) + 4
    if mode == "mono":
        specs[:, 0] = specs[:, 6] = 0.0
    return specs


def prepare():
    z = pd.read_csv(DEV / "presets.csv.gz")
    keys = list(develop())
    assert not np.isin(z.group, index()["fixed"][1]).any()
    lengths = z.groupby(["repeat", "fold"]).size().to_numpy()
    counts = np.r_[0, np.cumsum(lengths)]
    packed = np.zeros((len(z), 20, 26))
    observed = np.zeros((len(z), 20), bool)
    seg = {}
    check = []
    for j, (r, k, t, b) in enumerate(keys):
        start = counts[j]
        sl = slice(start, counts[j + 1])
        np.testing.assert_array_equal(z.group.to_numpy()[sl], b)
        q = data()[2][b]
        x, y, n, a, h = arrays(t)
        labels = responses(x, y, n, a, h)
        f = np.concatenate(
            [
                pairwise(x, n, q),
                trend_pairs(x, q),
                np.broadcast_to(np.log(labels), (len(q), *labels.shape)),
            ],
            axis=2,
        )
        for i in range(len(q)):
            take = x[:, 6] == q[i, 6]
            size = take.sum()
            packed[start + i, :size, :] = f[i, take]
            observed[start + i, :size] = True
        for rows, mat in operators(q):
            seg.setdefault(rows.shape[1], []).append((start + rows, mat))
        check.append((q, x, n, labels, z.raw_tree.to_numpy()[sl]))
    return z, packed, observed, seg, check


def model(params, u, ok, tree):
    import torch

    (
        xb,
        pf,
        s,
        h,
        b,
        t,
        match,
        rep,
        power,
        ap,
        ax,
        trend,
        ridge,
        bound,
        linear,
        label,
    ) = params[:, :, None, None].unbind(1)
    dx, dp, gs, gh, gb, gt, mass, nlog, lp, lx = u[:10, None].unbind(0)
    d = dx * xb + dp * pf + gs * s + gh * h + gb * b + gt * t
    logits = -power * torch.log1p(d) + mass * match + nlog * rep
    w = torch.softmax(torch.where(ok, logits, -1.0e6), 2)
    z = u[10 + trend[:, 0, 0].long()]
    mu = (w * z).sum(2, keepdims=True)
    c = z - mu
    slope = -mu / ((w * c.square()).sum(2, keepdims=True) + ridge)
    a = u[20 + label[:, 0, 0].long()] + ap * lp - ax * lx
    center = (w * a).sum(2, keepdims=True)
    delta = (w * c * slope * a).sum(2, keepdims=True).clamp(-bound, bound)
    pl = torch.exp(center + delta)
    pp = torch.exp(a)
    center = (w * pp).sum(2, keepdims=True)
    delta = (w * c * slope * pp).sum(2, keepdims=True)
    pp = (center + delta).clamp(center * torch.exp(-bound), center * torch.exp(bound))
    return torch.where(ok.any(1), (pl + (pp - pl) * linear)[:, :, 0], tree)


def smooth(ops, pred):
    import torch

    out = torch.zeros_like(pred)
    for ix, mat in ops:
        v = pred[:, ix]
        if ix.shape[1] == 3:
            m = torch.median(v, dim=2, keepdim=True).values
        else:
            m = v.mean(dim=2, keepdim=True)
        a = v.clamp(m - 0.1, m + 0.1)
        q = (mat[None] * a[:, :, None, :]).sum(-1)
        out.index_add_(1, ix.flatten(), q.flatten(1))
    return out


def run(d, batch):
    start = time.monotonic()
    card = choose()
    os.environ["CUDA_VISIBLE_DEVICES"] = "" if card is None else str(card)
    import torch

    dev = "cuda" if card is not None else "cpu"
    torch.set_num_threads(3)

    def tensor(a):
        return torch.tensor(a, dtype=torch.float32, device=dev)

    z, f, ok, seg, check = prepare()
    u = tensor(f.transpose(2, 0, 1)).contiguous()
    mask = torch.as_tensor(ok, device=dev)
    truth = tensor(z.truth.to_numpy())
    raw = tensor(z.y.to_numpy())
    tree = tensor(z.raw_tree.to_numpy())
    ops = [
        (
            torch.as_tensor(np.vstack([j[0] for j in s]), device=dev),
            tensor(np.vstack([j[1] for j in s])),
        )
        for s in seg.values()
    ]
    scores = []
    for mode in MODES:
        designs = sobol(d, mode)
        parts = []
        for i in range(0, len(designs), batch):
            cfg = designs[i : i + batch]
            val = model(tensor(cfg), u, mask, tree)
            joint = smooth(ops, val)
            if i == 0:
                spec = dict(zip(FIELDS, cfg[0]))
                cpu = []
                chk = []
                for q, x, n, y, fb in check:
                    a = local_prediction(x, n, q, y[:, int(spec["label"])], fb, spec)
                    cpu.extend(a)
                    chk.extend(forward(q, a))
                np.testing.assert_allclose(val[0].cpu().numpy(), cpu, atol=1e-5, rtol=0)
                np.testing.assert_allclose(
                    joint[0].cpu().numpy(), chk, atol=1e-5, rtol=0
                )
            errors = [val - truth, joint - truth, val - raw]
            result = torch.stack(
                [
                    v
                    for a in errors
                    for v in [a.square().mean(1).sqrt(), a.abs().mean(1)]
                ],
                dim=1,
            )
            parts.append(result.cpu().numpy())
        score = pd.DataFrame(designs, columns=FIELDS)
        score["mode"] = mode
        score["candidate"] = np.arange(len(score))
        score[["one", "one_mae", "joint", "joint_mae", "raw", "raw_mae"]] = np.vstack(
            parts
        )
        scores.append(score)
        print(mode, len(designs), round(time.monotonic() - start, 1), "seconds")
        for m in ["one", "joint", "raw"]:
            print(m, score.nsmallest(4, m).round(5).to_string(index=False))
    scores = pd.concat(scores, ignore_index=True)
    csv(scores, DEV / "sobol.csv.gz")
    write(
        DEV / "sobol.json",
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
            "power": d,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--power", type=int, default=15)
    p.add_argument("--batch", type=int, default=128)
    o = p.parse_args()
    run(o.power, o.batch)
