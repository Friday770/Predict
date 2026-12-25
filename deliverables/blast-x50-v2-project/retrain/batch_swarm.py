"""Outer test batches stay completely absent during the inner search."""

import argparse
import os
import time
from collections import defaultdict

import numpy as np
import pandas as pd
import torch

from retrain.base import csv, read, scores, write
from retrain.batch_data import DESIGNS, DEST, LEVELS, NROUND, TARGETS
from retrain.batch_mix import COMPONENTS, coefs
from retrain.optim import N_PARTICLES, SEED, STEPS, SWARMS, solve
from retrain.pso import device_config

PENALTY = 0.005
ORDERS = ["slope_lite" if s == "observed" else s for s in TARGETS]
POSITIONS = [LEVELS.index(i) for i in ORDERS]
CENTRE = np.zeros((len(TARGETS), 7))
CENTRE[:, 0] = [0.5, 0.7, 0.7, 0.7, 0.7, 0.7, 0.7]
CENTRE[:, 1] = 0.5
CENTRE[:, 4] = [0, 0, 0.1, 0.20, 0, 0.1, 0.20]
CENTRE[:, 5] = 0.20


def gpu_coefficients(theta):
    a, b, c, d, e, f, g = theta.unbind(-1)
    loc = c * (1 - d) * (1 - e)
    m = (1 - c) * (1 - d) * (1 - e)
    u = torch.stack(
        [m * (1 - g), m * g, d * (1 - e), e * (1 - f), e * f, loc * (1 - b), loc * b],
        dim=-1,
    )
    return torch.cat([(1 - a[..., None]) * u, a[..., None] * u], dim=-1)


def bases(inp):
    proc = inp[:, POSITIONS, :]
    return np.concatenate([np.broadcast_to(inp[:, 0:1, :], proc.shape), proc], -1)


def inner_cases(group, inner, outer, i, k):
    if k == 3:
        return np.arange(group.shape[1]), outer[i]
    t = np.flatnonzero(group[i] != k)
    # Given test batch k, train on the one other batch (numbers sum to 3).
    from_batch = 3 - k - group[i, t]
    assert (from_batch != group[i, t]).all() and (from_batch != k).all()
    return t, inner[i, from_batch, t]


def load():
    with np.load(DEST / "folds.npz") as pack:
        assert (
            tuple(pack["versions"]) == LEVELS and list(pack["components"]) == COMPONENTS
        )
        return tuple(pack[k] for k in ["assignment", "labels", "inner", "outer"])


def search(batch, device):
    groups, labels, inner, outer = load()
    begin = time.monotonic()
    count = len(groups)
    theta = np.empty((count, 4, len(TARGETS), SWARMS, 7))
    history = np.empty((*theta.shape[:-1], STEPS))
    jobs = defaultdict(list)
    for i in range(count):
        for k in range(4):
            t, p = inner_cases(groups, inner, outer, i, k)
            jobs[len(t)].append((i, k, bases(p), labels[i, t, : len(TARGETS)]))
    for n, j in jobs.items():
        for start in range(0, len(j), batch):
            part = j[start : start + batch]
            x = np.stack([a.transpose(1, 0, 2) for _, _, a, _ in part])
            y = np.stack([a.T for _, _, _, a in part])
            w, h = solve(
                x.reshape(-1, n, x.shape[-1]),
                y.reshape(-1, n),
                np.tile(CENTRE, (len(part), 1)),
                gpu_coefficients,
                coefs,
                device,
                PENALTY,
            )
            for m, (i, k, _, _) in enumerate(part):
                s = slice(m * len(TARGETS), (m + 1) * len(TARGETS))
                theta[i, k] = w[s]
                history[i, k] = h[s]
        print(
            "training size",
            n,
            "tasks",
            len(j),
            "elapsed",
            round(time.monotonic() - begin, 2),
        )
    np.savez_compressed(DEST / "search.npz", theta=theta, path=history)
    write(
        DEST / "swarm_run.json",
        {
            "device": device,
            "gpu": os.getenv("CUDA_VISIBLE_DEVICES"),
            "time": time.monotonic() - begin,
            "seed": SEED,
            "penalty": PENALTY,
            "eval": int(history.size * N_PARTICLES),
            "peak_MiB": torch.cuda.max_memory_allocated() // 2**20
            if device == "cuda"
            else 0,
            "targets": TARGETS,
            "orders": ORDERS,
            "centres": CENTRE,
            "steps": STEPS,
            "swarms": SWARMS,
            "particles": N_PARTICLES,
        },
    )


def report():
    raw, d = read()
    groups, labels, _, outer = load()
    with np.load(DEST / "search.npz") as pack:
        pars = pack["theta"]
    w = coefs(pars).mean(-2)
    c = coefs(CENTRE)
    result = []
    params = []
    for i, g in enumerate(groups):
        kind = DESIGNS[i // NROUND]
        xx = bases(outer[i])
        for k in range(4):
            for j, key in enumerate(TARGETS):
                params.append(
                    dict(
                        design=kind,
                        repeat=i % NROUND,
                        batch="ABCF"[k],
                        target=key,
                        processed=ORDERS[j],
                        **{f"w{h}": a for h, a in enumerate(w[i, k, j])},
                    )
                )
        p = np.sum(xx * w[i, g], -1)
        dflt = np.sum(xx * c, -1)
        for j, key in enumerate(TARGETS):
            tmp = d[["group", "members", "e_gpa", "n"]].copy()
            tmp["design"] = kind
            tmp["repeat"] = i % NROUND
            tmp["batch"] = np.array(list("ABC"))[g]
            tmp["target"] = key
            tmp["adjusted_m"] = labels[i, :, j]
            tmp["observed_m"] = labels[i, :, 0]
            tmp["pso"] = p[:, j]
            tmp["fixed"] = dflt[:, j]
            tmp["material"] = outer[i, :, j, 0]
            tmp["xgb"] = outer[i, :, j, 2]
            tmp["mean_e"] = outer[i, :, j, 3]
            tmp["median_e"] = outer[i, :, j, 4]
            result.append(tmp)
    out = pd.concat(result, ignore_index=True)
    csv(out, DEST / "predictions.csv.gz")
    csv(pd.DataFrame(params), DEST / "weights.csv")
    stats = []
    rounds = []
    for (kind, key), f in out.groupby(["design", "target"]):
        obs = f.merge(raw[["group", "x50_m"]], on="group", how="left")
        for model in ["pso", "fixed", "material", "xgb", "mean_e", "median_e"]:
            for label, a, col in [
                ("target", f, "adjusted_m"),
                ("observed", f, "observed_m"),
                ("event", obs, "x50_m"),
            ]:
                stats.append(
                    dict(
                        design=kind,
                        model=model,
                        target=key,
                        reference=label,
                        n=len(a),
                        **scores(a[col], a[model]),
                    )
                )
            for rep, z in f.groupby("repeat"):
                rounds.append(
                    dict(
                        design=kind,
                        model=model,
                        target=key,
                        repeat=rep,
                        **scores(z.adjusted_m, z[model]),
                        **{
                            "observed_" + k: v
                            for k, v in scores(z.observed_m, z[model]).items()
                        },
                    )
                )
    stat = pd.DataFrame(stats)
    csv(stat, DEST / "metrics.csv")
    csv(pd.DataFrame(rounds), DEST / "per_round.csv")
    print(
        stat.query(
            "reference=='target' and model in ['pso','fixed'] and target in ['observed','bounded','graph9','robust3','robust9']"
        )
        .round(5)
        .to_string(index=False)
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--batch", type=int, default=24)
    cli.add_argument("--cpu", action="store_true")
    cli.add_argument("--report", action="store_true")
    args = cli.parse_args()
    if not args.report:
        dv = device_config(args.cpu)
        search(args.batch if dv == "cuda" else 1, dv)
    report()
