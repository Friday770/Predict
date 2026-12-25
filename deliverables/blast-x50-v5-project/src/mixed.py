"""GPU batched multi-kernel regression with a random intercept for each E level."""

import time

import numpy as np
from scipy.stats import qmc

from common import RES, arrays, criterion, cv, report_cv, write_json
from mlp import init_gpu
from research import collect, output, scenarios


def settings(n=256):
    z = qmc.Sobol(13, seed=56621).random_base2(int(np.log2(n)))
    # main covariance = same-E intercept + local field + geometry + global similarity
    out = np.column_stack(
        [
            10 ** (0.25 + 1.55 * z[:, 0]),
            10 ** (-2.0 + 2.1 * z[:, 1]),
            10 ** (-2.0 + 2.0 * z[:, 2]),
            0.085 * 10 ** (1.05 * z[:, 3]),
            0.055 * 10 ** (1.2 * z[:, 4]),
            0.75 * 10 ** (0.93 * z[:, 5]),
            10 ** (-0.85 + 1.5 * z[:, 6]),
            z[:, 7],
            z[:, 8],
            z[:, 9],
            z[:, 10],
            z[:, 11],
            z[:, 12],
        ]
    )
    return out


def phi(x):
    s, h, b, t, p, u, e = x.T
    # Fixed physical units, no estimated normalization on held-out inputs.
    return np.column_stack(
        [s / 0.12, h / 1.6, b / 5.0, t * b / 20.0, p / 0.25, u / 0.55, e / 17.0]
    )


def batched(d, z, q, device="cuda", reps=3):
    import torch

    x, y = arrays(d)
    xz = arrays(z)[0]
    xx = np.r_[x, xz]
    n = d.n.to_numpy()
    N = len(x)

    def T(a):
        return torch.tensor(a, dtype=torch.float, device=device)

    cfg = T(q)

    def c(i):
        return cfg[:, i, None, None]

    h = T(phi(xx))
    raw = (h[:, None, :] - h[None, :, :]) ** 2
    local_xy = raw[:, :, 4] * 0.25**2 / c(4) ** 2 + raw[:, :, 5] * 0.55**2 / c(3) ** 2
    geom = raw[:, :, :4].sum(-1)
    same = raw[:, :, 6] == 0
    global_xy = raw[:, :, 4:6].sum(-1) + raw[:, :, 6] * 2 + geom * 0.25

    def matern(a):
        r = (a * 3.0).sqrt()
        return (1 + r) * torch.exp(-r)

    kernel = same * (
        c(0)
        + (1 - c(7)) * torch.exp(-0.5 * local_xy)
        + c(7) * matern(local_xy)
        + c(1) * matern(geom / c(5) ** 2)
    ) + c(2) * matern(global_xy)
    # Optional smooth global trend in log variables.
    logp = torch.log(h[:, 4] * 0.25)
    logu = torch.log(h[:, 5] * 0.55)
    offset = -c(10) * 0.24 * logp + c(11) * 0.16 * logu
    offset = offset[:, 0, :]
    yt = T(y)
    count = T(n)
    pred = np.full((len(q), reps, N), np.nan)
    test = None
    for r, t, v in cv(N, reps) + [(-1, np.arange(N), np.arange(N, len(xx)))]:
        if len(v) == 0:
            continue
        tt = torch.tensor(t, device=device)
        vv = torch.tensor(v, device=device)
        a = kernel.index_select(1, tt).index_select(2, tt)
        err = c(6)[:, 0, :] / count[tt].pow(c(8)[:, 0, :])
        a.diagonal(dim1=1, dim2=2).add_(err)
        ytrain = yt[tt]
        trend = offset[:, tt] * c(12)[:, 0, :]
        res = torch.stack([ytrain - trend * 0.25, ytrain.log() - trend], dim=-1)
        center = res.mean(1, keepdim=True)
        L, status = torch.linalg.cholesky_ex(a)
        if torch.any(status):
            raise ArithmeticError("Covariance factorization failed")
        w = torch.cholesky_solve(res - center, L)
        out = kernel.index_select(1, vv).index_select(2, tt) @ w + center
        drift = offset[:, vv] * c(12)[:, 0, :]
        ans = (1 - c(9)[:, 0, :]) * (out[:, :, 0] + drift * 0.25).clamp(min=0) + c(9)[
            :, 0, :
        ] * (out[:, :, 1] + drift).exp()
        if r == -1:
            test = ans.cpu().numpy()
        else:
            pred[:, r, v] = ans.cpu().numpy()
    assert np.isfinite(pred).all()
    return pred, test


def main():
    import torch
    from scipy.special import softmax

    init_gpu()
    torch.set_float32_matmul_precision("highest")
    q = settings(512)
    for key, d, z in scenarios("pilot"):
        dest = output("pilot", key, "mixed")
        dest.mkdir(exist_ok=True, parents=True)
        if (dest / "test.json").exists():
            continue
        st = time.monotonic()
        p, pz = batched(d, z, q)
        y = arrays(d)[1]
        values = np.array([criterion(y, ph) for ph in p])
        out = {
            f"mixed_{i}": pz[values.argsort()[:i]].mean(0) for i in [1, 8, 32, 128, 512]
        }
        for beta in [50, 200, 500]:
            out[f"avg_{beta}"] = softmax(-values * beta) @ pz
        np.savez_compressed(dest / "internal.npz", values=values, params=q)
        write_json(dest / "test.json", {"group": z.group.to_numpy(), "pred": out})
        print(
            key,
            round(time.monotonic() - st, 3),
            torch.cuda.max_memory_allocated() // 2**20,
            "MiB",
        )
    d, ps = collect("pilot", ["mixed"])
    print(report_cv(RES / "pilot" / "mixed", arrays(d)[1], ps).to_string(index=False))


if __name__ == "__main__":
    main()
