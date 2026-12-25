"""Vectorized multi-swarm search. Inputs are inner cross-predictions only."""

import numpy as np
import torch
from scipy.stats import qmc

SWARMS = 16
N_PARTICLES = 32
STEPS = 40
SEED = 147091


def group_weights(n, repeats=1):
    m = n // repeats
    assert m * repeats == n
    rng = np.random.default_rng(SEED)
    weight = rng.exponential(size=(SWARMS, m))
    weight = weight / weight.sum(1, keepdims=True)
    return np.tile(weight, repeats) / repeats


def solve(base, truth, origin, encode, decode, device, penalty=0.005, repeats=1):
    """Fit per-task shrunken Bayesian bootstrap PSO. Verify all swarm optima on CPU."""
    batch, n, dim = base.shape
    assert truth.shape == (batch, n)
    assert np.isfinite(base).all() and np.isfinite(truth).all()
    k = origin.shape[-1]

    def tensor(z):
        return torch.as_tensor(z, device=device, dtype=torch.float64)

    X = tensor(base).transpose(1, 2).contiguous()
    y = tensor(truth)[:, None, None]
    centers = tensor(origin)[:, None, None, :]
    weights = group_weights(n, repeats)
    w = tensor(weights)[None, :, None, :]

    def evaluate(theta):
        q = encode(theta)
        er = (
            torch.bmm(q.reshape(batch, -1, dim), X).reshape(
                batch, SWARMS, N_PARTICLES, n
            )
            - y
        )
        return (
            0.8 * (er.square() * w).sum(-1).sqrt()
            + 0.2 * (er.abs() * w).sum(-1)
            + penalty * (theta - centers).square().sum(-1)
        )

    seed = qmc.Sobol(k, seed=SEED).random_base2(9)
    z = tensor(seed.reshape(SWARMS, N_PARTICLES, k))[None].repeat(batch, 1, 1, 1)
    z[:, :, 0] = centers[:, :, 0]
    z[:, :, 1] = 0
    z[:, :, 2] = 0
    z[:, :, 2, 0] = 1.0
    g = torch.Generator(device=device).manual_seed(SEED)

    def rnd():
        return torch.rand(
            (1, SWARMS, N_PARTICLES, k), device=device, dtype=z.dtype, generator=g
        )

    vel = (rnd() - 0.5) * 0.20
    best = torch.full(z.shape[:-1], torch.inf, dtype=z.dtype, device=device)
    pos = z.clone()
    history = []
    for step in range(STEPS):
        cost = evaluate(z)
        pos = torch.where((cost < best)[..., None], z, pos)
        best = torch.minimum(best, cost)
        optimum, ind = best.min(-1)
        winner = pos.gather(2, ind[:, :, None, None].expand(-1, -1, 1, k))
        history.append(optimum)
        vel = (
            (0.85 - 0.50 * step / (STEPS - 1)) * vel
            + 1.5 * rnd() * (pos - z)
            + 1.5 * rnd() * (winner - z)
        ).clip(-0.25, 0.25)
        z = (z + vel).clip(0.0, 1.0)
        if (step + 1) % 5 == 0:
            count = N_PARTICLES // 4
            worst = best.argsort(-1)[:, :, -count:, None].expand(-1, -1, -1, k)
            points = winner + (0.40 - 0.35 * step / STEPS) * (rnd()[:, :, :count] - 0.5)
            z.scatter_(2, worst, points.clip(0, 1))
            vel.scatter_(2, worst, 0.0)
    theta = winner.squeeze(2).cpu().numpy()
    path = torch.stack(history, dim=-1).cpu().numpy()
    assert np.all(np.diff(path, axis=-1) <= 1e-12)
    wcpu = decode(theta)
    assert np.all(wcpu >= -1.0e-12) and np.max(abs(wcpu.sum(-1) - 1)) < 1e-12
    err = np.einsum("bgl,bnl->bgn", wcpu, base) - truth[:, None]
    val = (
        0.8 * np.sqrt((weights * err**2).sum(-1))
        + 0.2 * (weights * abs(err)).sum(-1)
        + penalty * np.square(theta - origin[:, None]).sum(-1)
    )
    np.testing.assert_allclose(val, path[:, :, -1], rtol=0, atol=1e-10)
    return theta, path
