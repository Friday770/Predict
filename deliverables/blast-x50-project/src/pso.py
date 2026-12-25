"""Adaptive distance regression with multiple independent PSO swarms.

For each fold we compute squared standardized input differences to its own
training rows. The GPU evaluates entire populations, folds and queries together.
Deployment only needs NumPy and the fitted scaling/anchor arrays.
"""

import time

import numpy as np
from scipy.stats import qmc

from common import RES, arrays, cv, load, report_cv, scores

DIM = 16


def make_pairs(x, t, v):
    f = np.column_stack([x, x[:, 2] * x[:, 3], x[:, 1] * x[:, 2], x[:, 3] / x[:, 1]])
    l = np.log(f)

    def dif(z):
        sd = z[t].std(axis=0)
        return ((z[v, None, :] - z[None, t, :]) / np.where(sd > 1e-7, sd, 1.0)) ** 2

    return np.concatenate(
        (dif(f), dif(l), (x[v, None, -1:] != x[None, t, -1:])), axis=-1
    )


def numpy_predict(pair, y, n, params):
    # Same equations as the batched CUDA evaluator. q has shape (particles,16).
    q = np.atleast_2d(np.asarray(params, float))
    w = 10.0 ** (-3.4 + 6.0 * q[:, :10])
    w = np.concatenate(
        (w * (1.0 - q[:, [10]]), w * q[:, [10]], 10.0 ** (-3.0 + 6.0 * q[:, [11]])),
        axis=1,
    )
    d = (w @ pair.reshape(-1, 21).T).reshape(len(q), len(pair), len(y))

    def a(j):
        return q[:, j, None, None]

    logits = (
        -(0.25 + 3.75 * a(12)) * np.log1p(d)
        - 10.0 ** (-4.0 + 4.0 * a(13)) * d
        + a(14) * np.log(n)
    )
    k = np.exp(logits - logits.max(axis=-1, keepdims=True))
    k /= k.sum(axis=-1, keepdims=True)
    return (1 - q[:, [15]]) * (k @ y) + q[:, [15]] * np.exp(k @ np.log(y))


def pso_predict(df, xnew, params):
    x, y = arrays(df)
    t = np.arange(len(x))
    v = len(x) + np.arange(len(xnew))
    pair = make_pairs(np.vstack([x, xnew]), t, v)
    return numpy_predict(pair, y, df.n.to_numpy(), params)


def build_cuda(df, splits, device):
    import torch

    x, y = arrays(df)
    n = df.n.to_numpy()
    rep = splits[-1][0] + 1
    N = len(x)
    a = np.zeros((rep, N, N, 21), "f")
    mask = np.full((rep, N, N), -1e20, "f")
    for r, t, v in splits:
        a[r, v[:, None], t[None, :]] = make_pairs(x, t, v)
        mask[r, v[:, None], t[None, :]] = 0.0

    def T(z):
        return torch.tensor(z, device=device, dtype=torch.float32)

    phi = T(a.reshape(-1, 21).T.copy())
    mask = T(mask.reshape(-1, N))
    y = T(y)
    u = torch.log(y)
    count = T(np.log(n))

    def predict(q):
        w = 10.0 ** (-3.4 + 6.0 * q[:, :10])
        w = torch.cat(
            (
                w * (1.0 - q[:, 10:11]),
                w * q[:, 10:11],
                10.0 ** (-3.0 + 6.0 * q[:, 11:12]),
            ),
            dim=1,
        )
        d = (w @ phi).reshape(len(q), rep * N, N)

        def s(j):
            return q[:, j, None, None]

        logits = (
            -(0.25 + 3.75 * s(12)) * torch.log1p(d)
            - 10.0 ** (-4.0 + 4.0 * s(13)) * d
            + s(14) * count
            + mask
        )
        k = torch.softmax(logits, dim=-1)
        return ((1.0 - q[:, 15:16]) * (k @ y) + q[:, 15:16] * torch.exp(k @ u)).reshape(
            len(q), rep, N
        )

    return predict, y


def search_pso(
    df, splits, seed=771, groups=12, pop=32, steps=60, device="cuda", mode="hybrid"
):
    import torch

    pred, y = build_cuda(df, splits, device)
    b = groups * pop
    rng = torch.Generator(device=device).manual_seed(seed)

    def rand(*size):
        return torch.rand(*size, device=device, generator=rng)

    def sobol():
        return torch.as_tensor(
            qmc.Sobol(DIM, seed=seed).random_base2(int(np.ceil(np.log2(b))))[:b],
            device=device,
            dtype=torch.float32,
        )

    q = sobol() if mode == "hybrid" else rand(b, DIM)
    speed = (rand(b, DIM) - 0.5) * 0.18
    idx = torch.arange(b, device=device) // pop
    best = q.clone()
    obj = torch.full((b,), torch.inf, device=device)
    trace = []
    for it in range(steps):
        p = pred(q)
        err = (p - y).reshape(b, -1)
        score = 0.8 * err.square().mean(1).sqrt() + 0.2 * err.abs().mean(1)
        improve = score < obj
        best = torch.where(improve[:, None], q, best)
        obj = torch.minimum(obj, score)
        val, leader = obj.view(groups, pop).min(dim=1)
        winner = best[torch.arange(groups, device=device) * pop + leader]
        trace.append(val)
        if mode == "random":
            q = rand(b, DIM)
            continue
        phase = it / max(1, steps - 1)
        inertia = 0.83 - 0.50 * phase if mode == "hybrid" else 0.72
        speed = (
            inertia * speed
            + 1.46 * rand(b, DIM) * (best - q)
            + 1.46 * rand(b, DIM) * (winner[idx] - q)
        ).clamp(-0.24, 0.24)
        q = (q + speed).clamp(0.0, 1.0)
        if mode == "hybrid" and it % 5 == 4:
            # Re-inject diversity in each swarm. Retain historical personal bests.
            order = obj.view(groups, pop).argsort(dim=1)
            bad = (
                order[:, -pop // 4 :]
                + torch.arange(groups, device=device)[:, None] * pop
            ).reshape(-1)
            scatter = winner[idx[bad]] + (0.23 - 0.19 * phase) * torch.randn(
                len(bad), DIM, device=device, generator=rng
            )
            q[bad] = torch.where(
                rand(len(bad), 1) < 0.25, rand(len(bad), DIM), scatter.clamp(0.0, 1.0)
            )
            speed[bad] = 0.0
    return (
        winner.cpu().numpy(),
        pred(winner).cpu().numpy(),
        torch.stack(trace).cpu().numpy(),
    )


def verify(df, splits, q, p):
    x, y = arrays(df)
    n = df.n.to_numpy()
    z = np.full_like(p, np.nan)
    for r, t, v in splits:
        z[:, r, v] = numpy_predict(make_pairs(x, t, v), y[t], n[t], q)
    np.testing.assert_allclose(z, p, atol=2e-5, rtol=1e-4)
    return z


if __name__ == "__main__":
    import torch

    import mlp

    mlp.init_gpu()
    torch.set_float32_matmul_precision("highest")
    d = load()
    x, y = arrays(d)
    sp = cv(len(d))
    for mode in ["random", "pso", "hybrid"]:
        st = time.monotonic()
        out = RES / "dev" / ("distance_" + mode)
        pp = {}
        params = {}
        trace = []
        for seed in [145, 572, 871]:
            q, p, h = search_pso(
                d, sp, seed=seed, groups=16, pop=48, steps=65, mode=mode
            )
            z = verify(d, sp, q, p)
            trace.append(h)
            for i, row in enumerate(q):
                key = f"{seed}_{i}"
                pp[key] = z[i]
                params[key] = row
        print(
            mode,
            "time",
            time.monotonic() - st,
            "peak MiB",
            torch.cuda.max_memory_allocated() // 2**20,
        )
        print(mode, "mean", scores(y, np.mean(list(pp.values()), 0)))
        print(report_cv(out, y, pp, params).head(3))
        np.save(out / "convergence.npy", np.concatenate(trace, 1))
