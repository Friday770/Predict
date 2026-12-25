"""Real-valued GA with diversity injection and early stopping on inner CV only."""

import argparse
import hashlib
from time import monotonic

import numpy as np
import pandas as pd
import torch
from scipy.stats import qmc

from common import RES, arrays, cv, load, scores, write_json
from ensemble import OUT, ROUNDS, secondary_splits
from fit import device_setup
from recipe import PRIOR, verify_inputs
from src.guarded import DIM, blend, parameters
from weighted import CENTER, distances, training

DEST = RES / "exploratory" / "evolution"
POP = 48
GROUPS = 8
LIMIT = 40
PATIENCE = 6
SEED = 228943
TOL = 2e-5
PENALTY = 0.012


def evaluator(d, trees, device):
    x, y = arrays(d)
    n = d.n.to_numpy()
    N = len(x)
    assert trees.shape == (ROUNDS, N)
    mask = np.full((ROUNDS, N, N), -1e25, dtype=np.float32)
    xx = np.zeros_like(mask)
    for r, t, v in cv(N, ROUNDS, 62911):
        assert set(t).isdisjoint(v)
        mask[r, v[:, None], t[None, :]] = 0
        base = x[t, 1] * x[t, 4]
        xx[r, v[:, None], t[None, :]] = (
            base[None, :] - (x[v, 1] * x[v, 4])[:, None]
        ) / max(base.std(), 1e-6)

    def T(a):
        return torch.tensor(a, device=device, dtype=torch.float32)

    dist = T(distances(x, x).reshape(-1, 6).T.copy())
    trees = T(trees.reshape(-1))
    logn = T(np.log(n))
    yt = T(y)
    ly = yt.log()
    lp = T(np.log(x[:, 4]))
    lu = T(np.log(x[:, 5]))
    ref = yt.repeat(ROUNDS)
    mask = T(mask)
    xx = T(xx.reshape(-1, N))
    xx2 = xx.square()

    def apply(z):
        q = parameters(z)
        one = torch.ones_like(q[0])
        coef = torch.stack(
            [
                q[0] ** -2,
                q[1] ** -2,
                one / CENTER[2] ** 2,
                one / CENTER[3] ** 2,
                q[2] ** 2,
                one,
            ],
            dim=1,
        )
        dx = (coef @ dist).view(len(z), N, N)
        logw = (
            -q[3][:, None, None] * torch.log1p(dx)
            - CENTER[6] * dx
            + q[4][:, None, None] * logn
        )
        w = torch.softmax(logw[:, None] + mask, dim=3).reshape(len(z), -1, N)
        offset = -q[6][:, None] * lp + q[7][:, None] * lu
        residual = (ly - offset)[:, None, :]
        ux = (w * xx).sum(2)
        uy = (w * residual).sum(2)
        var = ((w * xx2).sum(2) - ux.square()).clamp(min=0) + q[5][:, None]
        cov = (w * xx * residual).sum(2) - ux * uy
        h = ux.square() / var * w.square().sum(2)
        corr = (-ux * cov / var).clamp(-0.45, 0.45) / (1 + q[10][:, None] * h)
        local = torch.exp(uy + offset.repeat(1, ROUNDS)) * (
            1 + q[9][:, None] * torch.expm1(corr)
        )
        pred = q[8][:, None] * trees + (1 - q[8][:, None]) * local
        error = pred - ref
        raw = 0.8 * error.square().mean(1).sqrt() + 0.2 * error.abs().mean(1)
        return raw + PENALTY * z.square().mean(1), pred

    return apply


def optimize(d, trees, device):
    fit = evaluator(d, trees, device)
    rng = np.random.default_rng(SEED)
    start = qmc.Sobol(DIM, seed=SEED).random_base2(int(np.ceil(np.log2(POP * GROUPS))))[
        : POP * GROUPS
    ]
    z = start.reshape(GROUPS, POP, DIM) * 2 - 1
    z[:, 0] = 0
    log = []
    top = np.inf
    end = 0
    gap = 0
    for generation in range(LIMIT):
        raw, _ = fit(
            torch.as_tensor(z.reshape(-1, DIM), device=device, dtype=torch.float32)
        )
        loss = raw.cpu().numpy().reshape(GROUPS, POP)
        assert np.isfinite(loss).all()
        order = loss.argsort(1)
        elites = z[np.arange(GROUPS)[:, None], order[:, :12]]
        winners = elites[:, 0].copy()
        current = loss.min(1)
        if generation:
            assert np.all(current <= log[-1] + 1e-7)
        log.append(current)
        score = current.mean()
        if score < top - TOL:
            top = score
            end = generation
        gap = generation - end
        if generation >= 9 and gap >= PATIENCE:
            break

        def sample(elites=elites):
            return elites[
                np.arange(GROUPS)[:, None], rng.integers(12, size=(GROUPS, POP))
            ]

        alpha = rng.uniform(-0.15, 1.15, (GROUPS, POP, DIM))
        new = alpha * sample() + (1 - alpha) * sample()
        scale = max(0.02, 0.20 * 0.88**generation)
        new += rng.normal(size=new.shape) * scale * (rng.random(new.shape) < 0.35)
        new[:, :4] = elites[:, :4]
        new[:, -4:] = rng.uniform(-1, 1, (GROUPS, 4, DIM))
        z = new.clip(-1, 1)
    _, pred = fit(torch.as_tensor(winners, device=device, dtype=torch.float32))
    pred = pred.cpu().numpy().reshape(GROUPS, ROUNDS, len(d))
    x, y = arrays(d)
    n = d.n.to_numpy()
    for r, t, v in cv(len(d), ROUNDS, 62911):
        m = training(x[t], y[t], n[t], CENTER, PRIOR)
        check = blend(m, x[v], trees[r, v], winners)
        np.testing.assert_allclose(
            check, pred[:, r, :][:, v].mean(0), rtol=1e-4, atol=3e-5
        )
    return winners, np.stack(log), gap


def run(device):
    d = load(False)
    cache = DEST / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    start = monotonic()
    trace = []
    rows = []
    zero = np.zeros((1, DIM))
    for i, (name, r, t, v) in enumerate(secondary_splits(d)):
        a = d.iloc[t]
        tv = arrays(d.iloc[v])[0]
        with np.load(OUT / "cache" / f"{i:03}.npz") as fits:
            np.testing.assert_array_equal(fits["t"], t)
            np.testing.assert_array_equal(fits["v"], v)
            g = fits["outer_global"]
            inner = fits["inner_global"]
        ident = hashlib.sha256(
            inner.tobytes() + t.tobytes() + a.x50_m.to_numpy().tobytes()
        ).hexdigest()
        path = cache / f"{i:03}.npz"
        if not path.exists():
            w, h, gap = optimize(a, inner, device)
            tmp = path.with_suffix(".tmp.npz")
            np.savez_compressed(tmp, z=w, loss=h, ident=ident, gap=gap)
            tmp.replace(path)
        with np.load(path) as ck:
            assert ck["ident"] == ident
            w, h, gap = ck["z"], ck["loss"], ck["gap"]
        for j, values in enumerate(h):
            trace.append(
                {
                    "split_id": i,
                    "suite": name,
                    "repeat": r,
                    "generation": j + 1,
                    "mean_best": float(values.mean()),
                    "best": float(values.min()),
                    "last": j == len(h) - 1,
                }
            )
        if name == "deploy":
            write_json(
                DEST / "full.json",
                {
                    "members": w,
                    "generations": len(h),
                    "stagnant_steps": int(gap),
                    "seed": SEED,
                    "penalty": PENALTY,
                },
            )
            continue
        x, y = arrays(a)
        m = training(x, y, a.n.to_numpy(), CENTER, PRIOR)
        z = d.iloc[v][["group", "members", "x50_m"]].copy()
        z["split_id"] = i
        z["repeat"] = r
        z["suite"] = name
        z["equal"] = blend(m, tv, g, zero, False)
        z["damped"] = blend(m, tv, g, zero)
        z["genetic"] = blend(m, tv, g, w)
        z["average"] = (z.damped + z.genetic) / 2
        rows.append(z)
        if i % 15 == 0:
            print(
                "split",
                i,
                "generations",
                len(h),
                "elapsed",
                round(monotonic() - start, 2),
                "s",
            )
    p = pd.concat(rows, ignore_index=True).sort_values(["suite", "repeat", "group"])
    orig = pd.read_csv(OUT / "predictions.csv").sort_values(
        ["suite", "repeat", "group"]
    )
    np.testing.assert_allclose(p.equal, orig.equal, rtol=0, atol=1e-10)
    p.to_csv(DEST / "predictions.csv", index=False)
    pd.DataFrame(trace).to_csv(DEST / "history.csv", index=False)
    scoreset = [
        {"suite": s, "model": key, **scores(a.x50_m, a[key])}
        for s, a in p.groupby("suite")
        for key in ["equal", "damped", "genetic", "average"]
    ]
    tab = pd.DataFrame(scoreset)
    tab.to_csv(DEST / "metrics.csv", index=False)
    print(tab.round(6).to_string(index=False))
    if device == "cuda":
        print("peak MiB", torch.cuda.max_memory_allocated() // 2**20)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cpu", action="store_true")
    verify_inputs()
    run(device_setup(ap.parse_args().cpu))
