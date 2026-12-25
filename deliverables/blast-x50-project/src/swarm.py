"""Tune a local regression with GPU particle swarm optimization."""

import time

import numpy as np
from scipy.stats import qmc

from common import RES, arrays, cv, report_cv, scores, write_json
from weighted import (
    CENTER,
    NDIM,
    WIDTH,
    decode,
    distances,
    log_prior,
    predict,
    predict_members,
    training,
)


def gpu_function(d, sp, device, prior):
    import torch

    x, y = arrays(d)
    n = d.n.to_numpy()
    m = len(d)
    r = sp[-1][0] + 1
    pair = np.zeros((r, m, m, 6), "f")
    mask = np.full((r, m, m), -1.0e25, "f")
    obs = np.zeros((r, m, m, 5), "f")
    test = np.empty((r, m), "f")
    offsets = log_prior(x, prior)
    logres = np.log(y) - offsets
    for j, t, v in sp:
        assert len(set(t) & set(v)) == 0
        a = (j, v[:, None], t[None, :])
        pair[a] = distances(x[t], x[v])
        mask[a] = 0.0
        z = x[t, 1] * x[t, 4]
        scale = max(z.std(), 1e-6)
        # Center z on each query for numerical stability.
        delta = (z[None, :] - (x[v, 1] * x[v, 4])[:, None]) / scale
        obs[a + (0,)] = delta
        obs[a + (1,)] = logres[t]
        obs[a + (2,)] = delta**2
        obs[a + (3,)] = delta * logres[t]
        obs[a + (4,)] = np.log(n[t])
        test[j, v] = y[v]

    def T(x):
        return torch.tensor(x, dtype=torch.float32, device=device)

    phi = T(pair.reshape(-1, 6).T.copy())
    mask = T(mask.reshape(-1, m))
    xx, yy, xx2, xy, count = [T(a.reshape(-1, m)) for a in obs.transpose(3, 0, 1, 2)]
    y_true = T(test.reshape(-1))
    add = T(np.tile(offsets, r))
    origin = T(CENTER)
    width = T(WIDTH)

    def forecast(coords):
        q = origin * width**coords
        q[:, 7] = (origin[7] + 0.65 * coords[:, 7]).clamp(0.0, 1.0)
        coef = torch.cat(
            [q[:, :4].pow(-2), q[:, 4:5].square(), torch.ones_like(q[:, 0:1])], 1
        )
        dist = (coef @ phi).reshape(len(q), -1, m)
        logits = (
            -q[:, 5, None, None] * torch.log1p(dist)
            - q[:, 6, None, None] * dist
            + q[:, 7, None, None] * count
            + mask
        )
        w = torch.softmax(logits, dim=2)
        ux = (w * xx).sum(2)
        uy = (w * yy).sum(2)
        variance = ((w * xx2).sum(2) - ux.square()).clamp(min=0.0)
        slope = ((w * xy).sum(2) - ux * uy) / (variance + q[:, 8:9])
        corr = torch.clamp(-slope * ux, -q[:, 9:10], q[:, 9:10])
        return torch.exp(uy + corr + add)

    return forecast, y_true


def train_swarm(
    d,
    reps=5,
    n_swarm=16,
    size=24,
    steps=30,
    seed=7311,
    method="regularized",
    penalty=0.03,
    device="cuda",
    cvseed=7103,
    axes=None,
    prior=(0.0, 0.0),
):
    import torch

    sp = cv(len(d), reps, seed=cvseed)
    fn, yt = gpu_function(d, sp, device, prior)
    rng = torch.Generator(device=device).manual_seed(seed)

    def random(*shape):
        return torch.rand(*shape, device=device, generator=rng)

    b = n_swarm * size
    base = torch.arange(n_swarm, device=device) * size

    def generate():
        return random(b, NDIM) * 2.0 - 1

    if method == "regularized":
        h = qmc.Sobol(NDIM, seed=seed).random_base2(int(np.ceil(np.log2(b))))[:b]
        x = torch.tensor(h * 2.0 - 1.0, device=device, dtype=torch.float32)
    else:
        x = generate()
    x[base] = 0.0
    active = torch.ones(NDIM, device=device)
    if axes is not None:
        active.zero_()
        active[list(axes)] = 1.0
    velocity = generate() * 0.15
    lifetime = torch.full((b,), torch.inf, device=device)
    pbest = x.clone()
    history = []
    for k in range(steps):
        x = x * active
        p = fn(x)
        error = p - yt
        risk = 0.8 * error.square().mean(1).sqrt() + 0.2 * error.abs().mean(1)
        objective = risk + penalty * x.square().mean(1)
        pbest = torch.where((objective < lifetime)[:, None], x, pbest)
        lifetime = torch.minimum(lifetime, objective)
        best, ii = lifetime.reshape(n_swarm, size).min(1)
        chosen = pbest[base + ii]
        history.append(best)
        if method == "random":
            x = generate()
            continue
        phase = k / max(1, steps - 1)
        omega = 0.85 - 0.5 * phase if method == "regularized" else 0.72
        velocity = (
            omega * velocity
            + 1.46 * random(b, NDIM) * (pbest - x)
            + 1.46 * random(b, NDIM) * (chosen.repeat_interleave(size, dim=0) - x)
        ).clamp(-0.5, 0.5)
        x = (x + velocity).clamp(-1.0, 1.0)
        if method == "regularized" and k % 5 == 4:
            # Rejuvenate the poorest particles near the current swarm leader.
            rank = lifetime.reshape(n_swarm, size).argsort(dim=1)
            idx = (base[:, None] + rank[:, -size // 4 :]).reshape(-1)
            x[idx] = (
                chosen[idx // size] + (0.36 - 0.31 * phase) * generate()[idx]
            ).clamp(-1.0, 1.0)
            velocity[idx] = 0.0
    hat = fn(chosen).reshape(n_swarm, reps, -1).cpu().numpy()
    q = decode(chosen.cpu().numpy())
    xx, y = arrays(d)
    z = np.full(hat.shape, np.nan)
    for j, t, v in sp:
        z[:, j, v] = predict_members(
            training(xx[t], y[t], d.n.to_numpy()[t], q, prior), xx[v]
        )
    np.testing.assert_allclose(z, hat, atol=3e-5, rtol=1e-4)
    return q, z, torch.stack(history).cpu().numpy()


def pilot():
    import torch

    from mlp import init_gpu
    from research import collect, output, scenarios

    init_gpu()
    torch.set_float32_matmul_precision("highest")
    for key, d, z in scenarios("pilot"):
        dst = output("pilot", key, "swarm")
        dst.mkdir(exist_ok=True, parents=True)
        if (dst / "test.json").exists():
            continue
        st = time.monotonic()
        x, y = arrays(d)
        n = d.n.to_numpy()
        v = arrays(z)[0]
        out = {"fixed": predict(training(x, y, n, CENTER), v)}
        stats = {}
        for method, penalty in [
            ("random", 0.0),
            ("pso", 0.0),
            ("regularized", 0.0),
            ("regularized", 0.003),
            ("regularized", 0.01),
            ("regularized", 0.03),
            ("regularized", 0.1),
            ("pso", 0.03),
            ("random", 0.03),
        ]:
            q, p, h = train_swarm(d, method=method, penalty=penalty)
            k = method + "_" + str(penalty)
            out[k] = predict(training(x, y, n, q), v)
            stats[k] = {"history": h, "params": q, "inner": scores(y, p.mean(0))}
        write_json(dst / "internals.json", stats)
        write_json(dst / "test.json", {"group": z.group.to_numpy(), "pred": out})
        print(
            key,
            round(time.monotonic() - st, 2),
            torch.cuda.max_memory_allocated() // 2**20,
            "MiB",
        )
    d, ps = collect("pilot", ["swarm"])
    print(report_cv(RES / "pilot" / "swarm", arrays(d)[1], ps).to_string(index=False))


if __name__ == "__main__":
    pilot()
