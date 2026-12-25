"""Secondary analysis after the locked benchmark. No standalone test claim.

The GPU optimizes the mixing proportions and repeat weight jointly, using
fold-local predictions of three learners: constrained XGBoost, kernel mean,
and kernel linear trend. The test partition from the earlier benchmark is
not used to pick weights or report a second independent test result.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from time import monotonic

import numpy as np
import pandas as pd
from scipy.stats import qmc

from bench import base
from common import MODELS, RES, arrays, cv, features, load, scores, write_json
from evaluate import splits
from recipe import PRIOR, verify_inputs
from weighted import CENTER, predict_members, training

OUT = RES / "exploratory"
LEVELS = 21
ROUNDS = 5


def variants(d, xz):
    x, y = arrays(d)
    xgb = base("paper").fit(features(x, "phys"), y)
    g = xgb.predict(features(xz, "phys"))
    cfg = np.tile(CENTER, (2 * LEVELS, 1))
    cfg[:, 7] = np.tile(np.linspace(0, 1, LEVELS), 2)
    cfg[:LEVELS, 9] = 0.0
    m = training(x, y, d.n.to_numpy(), cfg, PRIOR)
    local = predict_members(m, xz).reshape(2, LEVELS, len(xz))
    return g, local


def secondary_splits(data):
    for r, t, v in cv(len(data), 20, 612071):
        yield "repeat", r, t, v
    for name in ["prefix", "near"]:
        for r, _, t, v in splits(data, name):
            yield name, r, t, v
    yield "deploy", 0, np.arange(len(data)), np.array([], int)


def cpu_part(arg):
    i, d, t, v = arg
    train = d.iloc[t]
    x, _y = arrays(train)
    g = np.full((ROUNDS, len(t)), np.nan)
    local = np.full((ROUNDS, 2, LEVELS, len(t)), np.nan)
    for r, a, b in cv(len(t), ROUNDS, 62911):
        assert set(t[a]).isdisjoint(t[b]) and set(t[a]).isdisjoint(v)
        pred, loc = variants(train.iloc[a], x[b])
        g[r, b] = pred
        local[r][:, :, b] = loc
    assert np.isfinite(g).all() and np.isfinite(local).all()
    if len(v):
        test_global, test_local = variants(train, arrays(d.iloc[v])[0])
    else:
        test_global = np.empty(0)
        test_local = np.empty((2, LEVELS, 0))
    np.savez_compressed(
        OUT / "cache" / f"{i:03}.npz",
        t=t,
        v=v,
        inner_global=g,
        inner_local=local,
        outer_global=test_global,
        outer_local=test_local,
    )
    return i


def prepare(workers):
    verify_inputs()
    d = load(False)
    (OUT / "cache").mkdir(parents=True, exist_ok=True)
    start = monotonic()
    with ProcessPoolExecutor(workers) as pool:
        jobs = [
            pool.submit(cpu_part, (i, d, t, v))
            for i, (_, _, t, v) in enumerate(secondary_splits(d))
            if not (OUT / "cache" / f"{i:03}.npz").exists()
        ]
        for j, f in enumerate(as_completed(jobs)):
            f.result()
            if j % 15 == 0:
                print(
                    "cached", j + 1, "of", len(jobs), "s", round(monotonic() - start, 1)
                )


def mix_numpy(g, local, theta):
    rho, wx, wt = theta.T
    pos = rho * (LEVELS - 1)
    lo = np.minimum(np.floor(pos).astype(int), LEVELS - 2)
    w = (pos - lo)[:, None]
    c = (1 - w) * local[0, lo] + w * local[0, lo + 1]
    t = (1 - w) * local[1, lo] + w * local[1, lo + 1]
    return wx[:, None] * g + (1 - wx[:, None]) * (
        (1 - wt[:, None]) * c + wt[:, None] * t
    )


def fit_mix(y, g, local, device, seed=92801, ns=16, size=24, steps=32):
    import torch

    def T(x):
        return torch.tensor(x, device=device, dtype=torch.float32)

    yref = T(np.tile(y, ROUNDS))
    glob = T(g.reshape(-1))
    ar = local.transpose(1, 2, 0, 3).reshape(2, LEVELS, -1)
    kernels = T(ar)
    rng = torch.Generator(device=device).manual_seed(seed)
    n = ns * size

    def random():
        return torch.rand(n, 3, generator=rng, device=device)

    def prediction(q):
        pos = q[:, 0] * (LEVELS - 1)
        j = pos.floor().long().clamp(0, LEVELS - 2)
        frac = (pos - j)[:, None]
        a = (1 - frac) * kernels[:, j] + frac * kernels[:, j + 1]
        c, t = a.unbind(0)
        p = q[:, 1:2]
        l = q[:, 2:3]
        return p * glob + (1 - p) * ((1 - l) * c + l * t)

    start = T(qmc.Sobol(3, seed=seed).random_base2(int(np.ceil(np.log2(n))))[:n])
    pop_id = torch.arange(ns, device=device) * size
    start[pop_id] = T([0.65, 1.0 / 3.0, 0.5])
    q = start.clone()
    velocity = (random() - 0.5) * 0.25
    pb = q.clone()
    val = torch.full((n,), torch.inf, device=device)
    hist = []
    for i in range(steps):
        err = prediction(q) - yref
        w = torch.stack(
            [q[:, 1], (1 - q[:, 1]) * (1 - q[:, 2]), (1 - q[:, 1]) * q[:, 2]], 1
        )
        penalty = (
            0.01 * ((w - 1.0 / 3.0) ** 2).sum(1)
            + 0.0003 * ((q[:, 0] - 0.65) / 0.65) ** 2
        )
        risk = 0.8 * err.square().mean(1).sqrt() + 0.2 * err.abs().mean(1) + penalty
        pb = torch.where((risk < val)[:, None], q, pb)
        val = torch.minimum(risk, val)
        score, k = val.view(ns, size).min(1)
        winner = pb[pop_id + k]
        hist.append(score)
        velocity = (
            (0.85 - 0.50 * i / (steps - 1)) * velocity
            + 1.46 * random() * (pb - q)
            + 1.46 * random() * (winner.repeat_interleave(size, 0) - q)
        ).clamp(-0.25, 0.25)
        q = (q + velocity).clamp(0.0, 1.0)
        if i % 5 == 4:
            order = val.view(ns, size).argsort(1)
            idx = (pop_id[:, None] + order[:, -size // 4 :]).reshape(-1)
            q[idx] = (
                winner[idx // size] + (0.3 - 0.26 * i / steps) * (random()[idx] - 0.5)
            ).clamp(0.0, 1.0)
            velocity[idx] = 0.0
    theta = winner.cpu().numpy().astype(float)
    np.testing.assert_allclose(
        mix_numpy(g.reshape(-1), ar, theta),
        prediction(winner).cpu().numpy(),
        atol=2e-6,
        rtol=1.0e-5,
    )
    return theta, torch.stack(hist).cpu().numpy()


def run(cpu):
    from fit import device_setup

    device = device_setup(cpu)
    verify_inputs()
    d = load(False)
    details = []
    rows = []
    for i, (name, r, t, v) in enumerate(secondary_splits(d)):
        with np.load(OUT / "cache" / f"{i:03}.npz") as data:
            assert np.array_equal(t, data["t"]) and np.array_equal(v, data["v"])
            theta, h = fit_mix(
                d.x50_m.to_numpy()[t], data["inner_global"], data["inner_local"], device
            )
            assert np.all(np.diff(h, axis=0) <= 1.0e-8)
            if name == "deploy":
                write_json(
                    MODELS / "ensemble.json",
                    {
                        "theta": theta,
                        "levels": LEVELS,
                        "basis": ["rho", "xgb_weight", "trend_fraction"],
                        "validation": "exploratory",
                        "prior": PRIOR,
                        "local": CENTER,
                    },
                )
                np.save(OUT / "history.npy", h)
                continue
            g = data["outer_global"]
            l = data["outer_local"]
            z = d.iloc[v][["group", "members", "n", "source", "x50_m"]].copy()
            z["suite"] = name
            z["repeat"] = r
            z["split_id"] = i
            z["xgb"] = g
            z["constant"] = l[0, 13]
            z["linear"] = l[1, 13]
            z["equal"] = (g + l[0, 13] + l[1, 13]) / 3.0
            z["pso_blend"] = mix_numpy(g, l, theta).mean(0)
            rows.append(z)
            details.append(
                {
                    "suite": name,
                    "repeat": r,
                    "split_id": i,
                    "rho": theta[:, 0].mean(),
                    "xgb_weight": theta[:, 1].mean(),
                    "trend_fraction": theta[:, 2].mean(),
                    "train_groups": "|".join(map(str, t)),
                    "eval_groups": "|".join(map(str, v)),
                }
            )
    a = pd.concat(rows, ignore_index=True).sort_values(["suite", "repeat", "group"])
    assert not a.duplicated(["suite", "repeat", "group"]).any()
    a.to_csv(OUT / "predictions.csv", index=False)
    table = []
    for suite, p in a.groupby("suite"):
        for _, sample in p.groupby("repeat"):
            assert len(sample) == 98
        for key in ["xgb", "constant", "linear", "equal", "pso_blend"]:
            table.append(
                {
                    "suite": suite,
                    "estimator": key,
                    **scores(p.x50_m.to_numpy(), p[key].to_numpy()),
                }
            )
    pd.DataFrame(details).to_csv(OUT / "splits.csv", index=False)
    print(pd.DataFrame(table).to_string(index=False))
    pd.DataFrame(table).to_csv(OUT / "metrics.csv", index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--step", choices=["prepare", "optimize", "both"], default="both")
    ap.add_argument("--cpu", action="store_true")
    opts = ap.parse_args()
    if opts.step != "optimize":
        prepare(opts.workers)
    if opts.step != "prepare":
        run(opts.cpu)
