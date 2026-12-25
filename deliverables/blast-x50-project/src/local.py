"""Constrained distance search and uncertainty over feature scales in tiny folds."""

import numpy as np
from scipy.stats import qmc

from common import RES, arrays, cv, report_cv, write_json
from pso import build_cuda, pso_predict
from research import collect, output, scenarios


def anchors(mode):
    # Units are normalized search coordinates, not the kernel weights.
    if mode == "focus":
        center = [
            0.16,
            0.18,
            0.35,
            0.16,
            0.53,
            0.82,
            0.85,
            0.17,
            0.17,
            0.2,
            0.35,
            0.88,
            0.22,
            0.40,
            0.69,
            0.67,
        ]
        width = [
            0.16,
            0.18,
            0.30,
            0.16,
            0.26,
            0.18,
            0.15,
            0.17,
            0.17,
            0.2,
            0.35,
            0.12,
            0.22,
            0.28,
            0.31,
            0.33,
        ]
    elif mode == "core":
        center = [
            0.0,
            0.0,
            0.22,
            0.0,
            0.54,
            0.87,
            0.87,
            0.0,
            0.0,
            0.0,
            0.25,
            0.88,
            0.17,
            0.42,
            0.75,
            0.75,
        ]
        width = [
            0.0,
            0.0,
            0.22,
            0.0,
            0.15,
            0.13,
            0.13,
            0.0,
            0.0,
            0.0,
            0.25,
            0.12,
            0.15,
            0.21,
            0.25,
            0.25,
        ]
    elif mode == "site":
        center = [
            0.22,
            0.22,
            0.3,
            0.23,
            0.45,
            0.62,
            0.64,
            0.25,
            0.18,
            0.15,
            0.5,
            0.93,
            0.15,
            0.32,
            0.5,
            0.55,
        ]
        width = [
            0.22,
            0.22,
            0.3,
            0.23,
            0.35,
            0.36,
            0.26,
            0.25,
            0.18,
            0.15,
            0.5,
            0.07,
            0.14,
            0.30,
            0.5,
            0.45,
        ]
    elif mode == "neutral":
        center = [
            0.35,
            0.35,
            0.35,
            0.35,
            0.46,
            0.56,
            0.61,
            0.35,
            0.28,
            0.22,
            0.5,
            0.75,
            0.27,
            0.34,
            0.5,
            0.5,
        ]
        width = [
            0.35,
            0.35,
            0.35,
            0.35,
            0.41,
            0.42,
            0.37,
            0.35,
            0.28,
            0.22,
            0.5,
            0.25,
            0.27,
            0.34,
            0.5,
            0.5,
        ]
    else:
        raise ValueError(mode)
    return np.asarray(center), np.asarray(width)


def search_constrained(
    df, mode, seed=2665, reps=4, steps=24, swarm=32, size=16, device="cuda"
):
    import torch

    sp = cv(len(df), reps)
    pred, y = build_cuda(df, sp, device)

    def T(x):
        return torch.tensor(x, dtype=torch.float, device=device)

    center, width = map(T, anchors(mode))
    rng = torch.Generator(device=device).manual_seed(seed)

    def random():
        return torch.rand(swarm * size, 16, device=device, generator=rng)

    full = qmc.Sobol(16, seed=seed).random_base2(int(np.ceil(np.log2(swarm * size))))[
        : swarm * size
    ]
    x = T(full * 2 - 1)
    v = 0.3 * (random() - 0.5)
    past = x.clone()
    o = torch.full((swarm * size,), float("inf"), device=device)
    g = torch.arange(swarm, device=device) * size
    track = []
    out = {}
    for i in range(steps):
        scale = center + x * width
        p = pred(scale)
        err = (p - y).reshape(len(p), -1)
        # Constrain scale drift in sparse folds. Units of the penalty are metres.
        risk = 0.8 * err.square().mean(1).sqrt() + 0.2 * err.abs().mean(1)
        penalty = 0.004 * ((x * (width > 0)).square()).mean(1)
        score = risk + penalty
        past = torch.where((score < o)[:, None], x, past)
        o = torch.minimum(o, score)
        loss, b = o.view(swarm, size).min(1)
        leader = past[g + b]
        track.append(loss)
        if i == 0:
            out["pool"] = scale.cpu().numpy()
        if i + 1 in (1, 5, steps):
            out[f"iter{i + 1}"] = (center + leader * width).cpu().numpy()
        v = (
            v * (0.8 - 0.4 * i / steps)
            + 1.45 * random() * (past - x)
            + 1.45 * random() * (leader.repeat_interleave(size, 0) - x)
        ).clamp(-0.5, 0.5)
        x = (x + v).clamp(-1, 1)
    return out, torch.stack(track).cpu().numpy()


def do_pilot():
    import torch

    import mlp

    mlp.init_gpu()
    torch.set_float32_matmul_precision("highest")
    for key, d, z in scenarios("pilot"):
        dest = output("pilot", key, "local")
        dest.mkdir(exist_ok=True, parents=True)
        out = {}
        ps = {}
        if (dest / "test.json").exists():
            continue
        for mode in ["focus", "core", "site", "neutral"]:
            opts, trace = search_constrained(d, mode)
            for tag, q in opts.items():
                k = mode + "_" + tag
                out[k] = pso_predict(d, arrays(z)[0], q).mean(0)
            out[mode + "_center"] = pso_predict(d, arrays(z)[0], anchors(mode)[0])[0]
            ps[mode] = {"trace": trace, "particles": opts["iter24"]}
        write_json(dest / "test.json", {"group": z.group.to_numpy(), "pred": out})
        write_json(dest / "search.json", ps)
        print(key, "max MiB", torch.cuda.max_memory_allocated() // 2**20)
    d, ps = collect("pilot", ["local"])
    print(report_cv(RES / "pilot" / "local", arrays(d)[1], ps).to_string(index=False))


if __name__ == "__main__":
    do_pilot()
