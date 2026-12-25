"""Train many fold-independent small regression networks simultaneously via CUDA bmm."""

import argparse
import os
from time import monotonic

import numpy as np
from scipy.stats import qmc

from common import DEV_REPS, RES, arrays, cv, features, load, report_cv

D = 32
WIDTH = 64


def prepare(x, t, view):
    # All centering and category levels are fitted on this training fold.
    f = features(x, view)
    ft = f[t]
    center = ft.mean(0)
    sd = ft.std(0)
    levels = np.unique(x[t, -1])
    assert len(levels) <= D - 12
    scale = np.where(sd < 1e-6, 1.0, sd)
    meta = {"center": center, "scale": scale, "levels": levels, "view": view}
    return projection(x, meta), meta


def projection(x, meta):
    z = np.zeros((len(x), D), dtype=np.float32)
    f = features(x, meta["view"])
    norm = np.clip((f - meta["center"]) / meta["scale"], -4.0, 4.0)
    z[:, : f.shape[1]] = norm
    levels = meta["levels"]
    z[:, 12 : 12 + len(levels)] = x[:, [-1]] == levels
    return z


def config_set(n, seed=551):
    z = qmc.Sobol(12, seed=seed).random_base2(int(np.ceil(np.log2(n))))[:n]
    opts = []
    for a in z:
        cfg = {
            "view": ["raw", "log", "phys", "lphys", "plus", "rock", "reduced", "geom"][
                int(a[0] * 8)
            ],
            "target": ["linear", "sqrt", "log"][int(a[1] * 3)],
            "e": 10 ** (-0.5 + 1.3 * a[2]),
            "cat": float(6 * a[3] ** 1.6 if a[3] > 0.2 else 0),
            "geo": 10 ** (-0.8 + 1.05 * a[4]),
            "p": 10 ** (-1.0 + 1.3 * a[5]),
            "u": 10 ** (-0.8 + 1.1 * a[6]),
            "lr": 10 ** (-3.25 + 1.55 * a[7]),
            "decay": 10 ** (-3.0 + 3.1 * a[8]),
            "jitter": float(0.2 * a[9] ** 2 if a[9] > 0.35 else 0),
            "huber": float(10 ** (-1.0 + 2 * a[10])),
            "freq": float(round(a[11])),
        }
        opts.append(cfg)
    return opts


def feature_weight(c):
    v = c["view"]
    p = {"phys": 3, "lphys": 3, "rock": 1, "reduced": 2}.get(v, 4)
    w = np.zeros(D)
    w[:12] = c["geo"]
    w[p : p + 3] = [c["p"], c["u"], c["e"]]
    w[12:] = c["cat"]
    return w


def init_gpu():
    import torch

    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.18, 0)
    print(
        "CUDA_VISIBLE_DEVICES",
        os.environ.get("CUDA_VISIBLE_DEVICES"),
        torch.cuda.get_device_properties(0),
    )
    torch.set_float32_matmul_precision("high")


def train_batch(
    df,
    configs,
    seeds,
    folds,
    checkpoints,
    activation="silu",
    seed=6591,
    device="cuda",
    export=False,
):
    import torch
    import torch.nn.functional as F

    x, y = arrays(df)
    n = df.n.to_numpy()
    nf = len(folds)
    nc = len(configs)
    batch = nc * nf * seeds
    reps = 1 + folds[-1][0]
    idx = np.arange(nc).repeat(nf * seeds)
    cache = {}
    x_all = np.empty((nc, nf, len(x), D), "f")
    targets = np.empty((nc, nf, len(x), 1), "f")
    weights = np.zeros_like(targets)
    bases = np.empty((nc, nf))
    scales = np.empty((nc, nf))
    for j, c in enumerate(configs):
        w = feature_weight(c)
        target = {"linear": y, "sqrt": np.sqrt(y), "log": np.log(y)}[c["target"]]
        for i, (r, t, v) in enumerate(folds):
            key = (c["view"], i)
            if key not in cache:
                cache[key] = prepare(x, t, c["view"])
            x_all[j, i] = cache[key][0] * w
            b = target[t].mean()
            s = target[t].std() + 1e-7
            bases[j, i] = b
            scales[j, i] = s
            targets[j, i, :, 0] = (target - b) / s
            weights[j, i, t, 0] = n[t] ** c["freq"]

    def tensor(a):
        return torch.as_tensor(a, device=device, dtype=torch.float32)

    def expand(a):
        return tensor(a.reshape(-1, *a.shape[2:])).repeat_interleave(seeds, dim=0)

    X = expand(x_all)
    Y = expand(targets)
    W = expand(weights)
    # Only rows with nonzero training weight receive gradients. No batch normalization.
    W = W / W.sum(dim=1, keepdim=True)
    W = W.contiguous()

    def par(name):
        return tensor([c[name] for c in configs])[tensor(idx).long()].view(batch, 1, 1)

    lr = par("lr")
    decay = par("decay")
    delta = par("huber")
    noise = par("jitter")
    gen = torch.Generator(device=device).manual_seed(seed)

    def param(m, k, scale):
        a = torch.randn(seeds, m, k, device=device, generator=gen) * scale
        return a.repeat(nc * nf, 1, 1).requires_grad_()

    # Use common random initializations across configurations for less noisy comparisons.
    params = [
        param(D, WIDTH, 1 / 3),
        param(1, WIDTH, 0.12),
        param(WIDTH, WIDTH, 1 / WIDTH**0.5),
        param(1, WIDTH, 0.12),
        param(WIDTH, 1, 1 / WIDTH**0.5),
        param(1, 1, 0.01),
    ]
    h = (
        F.silu
        if activation == "silu"
        else torch.tanh
        if activation == "tanh"
        else F.relu
    )

    def forward(z):
        w1, b1, w2, b2, w3, b3 = params
        a = h(torch.baddbmm(b1, z, w1))
        a = h(torch.baddbmm(b2, a, w2))
        return torch.baddbmm(b3, a, w3)

    m = [torch.zeros_like(p) for p in params]
    v = [torch.zeros_like(p) for p in params]
    saved = {}
    jitter_mask = tensor([1.0] * 12 + [0.0] * (D - 12))
    for epoch in range(1, max(checkpoints) + 1):
        noisy = (
            X + torch.randn(X.shape, device=device, generator=gen) * noise * jitter_mask
        )
        err = forward(noisy) - Y
        loss = ((torch.sqrt(1.0 + (err / delta) ** 2) - 1.0) * delta.square() * W).sum()
        loss.backward()
        with torch.no_grad():
            for p, ma, va in zip(params, m, v):
                ma.lerp_(p.grad, 0.1)
                va.mul_(0.999).addcmul_(p.grad, p.grad, value=0.001)
                p.mul_(1 - lr * decay)
                p.sub_(
                    lr
                    * ((1 - 0.999**epoch) ** 0.5 / (1 - 0.9**epoch))
                    * ma
                    / (va.sqrt() + 1.0e-8)
                )
                p.grad = None
            if epoch in checkpoints:
                pred = forward(X).view(nc, nf, seeds, len(y)).cpu().numpy()
                pred = pred * scales[:, :, None, None] + bases[:, :, None, None]
                out = np.full((nc, reps, len(x)), np.nan)
                for j, c in enumerate(configs):
                    q = pred[j]
                    if c["target"] == "sqrt":
                        q = np.maximum(q, 0) ** 2
                    if c["target"] == "log":
                        q = np.exp(q.clip(-10, 3))
                    q = np.maximum(0, q).mean(1)
                    for i, (r, _, val) in enumerate(folds):
                        out[j, r, val] = q[i, val]
                saved[epoch] = out
    if export:
        assert nc == nf == 1
        return {
            "params": [p.detach().cpu().numpy() for p in params],
            "config": configs[0],
            "base": bases.item(),
            "scale": scales.item(),
            "activation": activation,
            "meta": cache[(configs[0]["view"], 0)][1],
        }
    return saved


def predict_cpu(net, x):
    w1, b1, w2, b2, w3, b3 = net["params"]
    c = net["config"]
    z = projection(x, net["meta"]) * feature_weight(c)

    def h(z):
        if net["activation"] == "relu":
            return z.clip(min=0)
        return (
            np.tanh(z)
            if net["activation"] == "tanh"
            else z / (1 + np.exp(-z.clip(-80, 80)))
        )

    y = (h(h(z @ w1 + b1) @ w2 + b2) @ w3 + b3)[..., 0]
    y = y * net["scale"] + net["base"]
    if c["target"] == "sqrt":
        y = np.maximum(y, 0) ** 2
    if c["target"] == "log":
        y = np.exp(y.clip(-10, 3))
    return np.maximum(y, 0).mean(0)


def screen(act, n, batch, seeds):
    import torch

    d = load()
    _, y = arrays(d)
    options = config_set(n)
    splits = cv(len(y), 2)
    dest = RES / "dev" / ("mlp_" + act)
    ps = {}
    params = {}
    for a in range(0, n, batch):
        start = monotonic()
        pred = train_batch(
            d, options[a : a + batch], seeds, splits, [30, 60, 120, 240], activation=act
        )
        for epoch, out in pred.items():
            for j, z in enumerate(out):
                key = f"{a + j}_{epoch}"
                params[key] = {**options[a + j], "epoch": epoch, "act": act}
                ps[key] = z
        top = report_cv(dest, y, ps, params)
        print(
            act,
            a + len(out),
            "of",
            n,
            "sec",
            round(monotonic() - start, 1),
            "max MiB",
            torch.cuda.max_memory_allocated() // 2**20,
            top.iloc[0].to_dict(),
        )
    best = list(dict.fromkeys(int(k.split("_")[0]) for k in top.name))[:32]
    refined = [options[i] for i in best]
    spl = cv(len(y), DEV_REPS)
    ys = {}
    new = {}
    for a in range(0, len(refined), 8):
        pred = train_batch(
            d,
            refined[a : a + 8],
            12,
            spl,
            [30, 60, 120, 240],
            activation=act,
            seed=17171,
        )
        for epoch, out in pred.items():
            for j, z in enumerate(out):
                key = f"{best[a + j]}_{epoch}"
                ys[key] = z
                new[key] = params[key]
        tab = report_cv(dest / "refine", y, ys, new)
        print("refine", a, tab.iloc[0].to_dict())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--activation", default="silu")
    p.add_argument("--configs", type=int, default=256)
    p.add_argument("--seeds", type=int, default=4)
    p.add_argument("--batch", type=int, default=64)
    a = p.parse_args()
    init_gpu()
    screen(a.activation, a.configs, a.batch, a.seeds)
