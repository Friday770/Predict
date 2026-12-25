"""A second optimizer ablation. Does re-estimating both prior powers generalize?"""

import time

import numpy as np
import pandas as pd
from scipy.stats import qmc

from common import RES, arrays, cv, load, report_cv
from weighted import CENTER, distances, predict, training


def features_for_folds(d, splits):
    x, y = arrays(d)
    n = d.n.to_numpy()
    m = len(x)
    # delta vectors for z and the three log-responses, plus normalized log similarity
    folded = np.zeros((splits[-1][0] + 1, m, m, 6), dtype=np.float32)
    folded[:, :, :, 4] = -1.0e25
    for r, t, v in splits:
        a = (r, v[:, None], t[None, :])
        dx = distances(x[t], x[v]) @ np.r_[CENTER[:4] ** -2, CENTER[4] ** 2, 1.0]
        z = x[:, 1] * x[:, 4]
        folded[a + (0,)] = (z[t] - z[v, None]) / max(z[t].std(), 1e-6)
        folded[a + (1,)] = np.log(y[t])
        folded[a + (2,)] = np.log(x[t, 4]) - np.log(x[v, None, 4])
        folded[a + (3,)] = np.log(x[t, 5]) - np.log(x[v, None, 5])
        folded[a + (4,)] = -CENTER[5] * np.log1p(dx) - CENTER[6] * dx
        folded[a + (5,)] = np.log(n[t])
    return folded.reshape(-1, m, 6)


def project(q):
    return q * np.array([0.65, 0.15, 0.20]) + np.array([0.65, -0.1, 0.2])


def run_opt(
    df,
    device="cuda",
    reps=5,
    seed=16453,
    steps=24,
    pop=20,
    groups=8,
    penalties=(0.0, 0.0005, 0.003, 0.01),
):
    import torch

    folds = cv(len(df), reps)
    z, ly, lp, lu, lw, ln = torch.tensor(
        features_for_folds(df, folds), device=device
    ).unbind(-1)
    target = torch.tensor(
        np.tile(arrays(df)[1], reps), device=device, dtype=torch.float32
    )
    tot = pop * groups * len(penalties)
    penalty = torch.tensor(penalties, device=device).repeat_interleave(groups * pop)
    rng = torch.Generator(device=device).manual_seed(seed)

    def rnd():
        return torch.rand(tot, 3, device=device, generator=rng)

    def forecast(q):
        rho = (0.65 + 0.65 * q[:, 0:1]).clamp(0.0, 1.0)
        a = (-0.10 + 0.15 * q[:, 1:2]).clamp(-0.35, 0.0)
        b = (0.20 + 0.20 * q[:, 2:3]).clamp(0.0, 0.5)
        w = torch.softmax(lw + rho[:, :, None] * ln, dim=2)
        y = ly - a[:, :, None] * lp - b[:, :, None] * lu
        mx = (w * z).sum(-1)
        my = (w * y).sum(-1)
        cov = (w * y * z).sum(-1) - mx * my
        var = ((w * z.square()).sum(-1) - mx.square()).clamp(min=0.0)
        return torch.exp(
            my + (-mx * cov / (var + CENTER[8])).clamp(-CENTER[9], CENTER[9])
        )

    q = (
        torch.tensor(
            qmc.Sobol(3, seed=seed).random_base2(int(np.ceil(np.log2(tot))))[:tot],
            device=device,
            dtype=torch.float32,
        )
        * 2
        - 1.0
    )
    idx = torch.arange(0, tot, pop, device=device)
    q[idx] = 0.0
    pb = q.clone()
    speed = (rnd() - 0.5) * 0.45
    score = torch.full((tot,), torch.inf, device=device)
    seq = []
    for k in range(steps):
        err = forecast(q) - target
        objective = (
            0.8 * err.square().mean(1).sqrt()
            + 0.2 * err.abs().mean(1)
            + penalty * q.square().mean(1)
        )
        pb = torch.where((objective < score)[:, None], q, pb)
        score = torch.minimum(score, objective)
        loss, ii = score.reshape(-1, pop).min(1)
        best = pb[idx + ii]
        seq.append(loss)
        speed = (
            (0.83 - 0.5 * k / (steps - 1)) * speed
            + 1.46 * rnd() * (pb - q)
            + 1.46 * rnd() * (best.repeat_interleave(pop, 0) - q)
        ).clamp(-0.5, 0.5)
        q = (q + speed).clamp(-1.0, 1.0)
    params = project(best.cpu().numpy()).clip([0.0, -0.35, 0.0], [1.0, 0.0, 0.5])
    preds = forecast(best).cpu().numpy().reshape(len(penalties), groups, reps, -1)
    trace = torch.stack(seq, 1).cpu().numpy().reshape(len(penalties), groups, steps)
    return {
        pen: (params.reshape(len(penalties), groups, 3)[i], preds[i], trace[i])
        for i, pen in enumerate(penalties)
    }


def physical_predict(d, z, q):
    x, y = arrays(d)
    n = d.n.to_numpy()
    result = []
    for rho, a, b in q:
        par = CENTER.copy()
        par[7] = rho
        result.append(predict(training(x, y, n, par, (a, b)), z))
    return np.array(result)


def main():
    import torch

    from mlp import init_gpu

    init_gpu()
    torch.set_float32_matmul_precision("highest")
    d = load()
    reps = 20
    ps = {}
    detail = []
    st = time.monotonic()
    for i, (r, t, v) in enumerate(cv(len(d), reps, 5012026)):
        a = d.iloc[t]
        b = d.iloc[v]
        xv = arrays(b)[0]
        h = run_opt(a)
        for penalty, (q, p, trace) in h.items():
            key = f"prior_fit_{penalty}"
            if key not in ps:
                ps[key] = np.full((reps, len(d)), np.nan)
            if i == 0:
                for j, u, w in cv(len(a), 5):
                    check = physical_predict(a.iloc[u], arrays(a.iloc[w])[0], q)
                    np.testing.assert_allclose(check, p[:, j, w], atol=2e-5, rtol=2e-5)
            ps[key][r, v] = physical_predict(a, xv, q).mean(0)
            detail.append(
                {
                    "fold": i,
                    "penalty": penalty,
                    "rho": q[:, 0].mean(),
                    "p": q[:, 1].mean(),
                    "u": q[:, 2].mean(),
                }
            )
        if (i + 1) % 10 == 0:
            print(i + 1, round(time.monotonic() - st, 1))
    dest = RES / "dev" / "priors"
    print(report_cv(dest, arrays(d)[1], ps).to_string(index=False))
    pd.DataFrame(detail).to_csv(dest / "weights.csv", index=False)


if __name__ == "__main__":
    main()
