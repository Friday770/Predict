"""Nested, independent hyperparameter searches for the two GPU candidates."""

import argparse
import copy
import time

import numpy as np

from common import RES, arrays, criterion, cv, report_cv, write_json
from mlp import config_set, init_gpu, predict_cpu, train_batch
from pso import pso_predict, search_pso, verify
from research import collect, output, scenarios


def pso_job(d, z, dest, variants):
    import torch

    torch.set_float32_matmul_precision("highest")
    x, y = arrays(d)
    xz = arrays(z)[0]
    sp = cv(len(x), 4)
    params = {}
    pred = {}
    internal = {}
    for mode in variants:
        q, p, h = search_pso(d, sp, seed=10831, groups=16, pop=40, steps=55, mode=mode)
        v = verify(d, sp, q, p)
        params[mode] = q
        internal[mode] = v
        internal[mode + "_trace"] = h
        if len(xz):
            forecast = pso_predict(d, xz, q)
            pred["dist_" + mode] = forecast.mean(0)
            pred["dist_" + mode + "_1"] = forecast[np.argmin(h[-1])]
        if mode == "pso":
            np.savez_compressed(dest / "compact.npz", q=q, x=x, y=y, n=d.n.to_numpy())
    write_json(dest / "selected.json", params)
    np.savez_compressed(dest / "internal.npz", groups=d.group.to_numpy(), **internal)
    write_json(dest / "test.json", {"group": z.group.to_numpy(), "pred": pred})


def evolve(cfg, rng):
    # Continuous mutations in log scale around elites, plus categorical mutations.
    c = copy.deepcopy(cfg)
    for key, (lo, hi) in {
        "p": (0.05, 3.0),
        "u": (0.07, 4.0),
        "geo": (0.06, 1.8),
        "e": (0.2, 8.0),
        "cat": (0.1, 7.0),
        "huber": (0.05, 8.0),
        "lr": (0.0005, 0.016),
        "decay": (0.0005, 1.25),
    }.items():
        if rng.random() < 0.8:
            c[key] = float(np.clip(c[key] * np.exp(rng.normal(0, 0.48)), lo, hi))
    if rng.random() < 0.24:
        c["view"] = str(
            rng.choice(
                ["raw", "phys", "log", "lphys", "plus", "rock", "reduced", "geom"]
            )
        )
    if rng.random() < 0.21:
        c["target"] = str(rng.choice(["linear", "sqrt", "log"]))
    if rng.random() < 0.27:
        c["jitter"] = float(0.2 * rng.random() ** 2 if rng.random() < 0.6 else 0.0)
    if rng.random() < 0.22:
        c["freq"] = 1.0 - c["freq"]
    return c


def rank_net(d, options, sp, seeds, seed, steps, batch):
    y = arrays(d)[1]
    res = []
    for a in range(0, len(options), batch):
        part = options[a : a + batch]
        ep = train_batch(d, part, seeds, sp, steps, activation="relu", seed=seed)
        for j, cfg in enumerate(part):
            k = min(steps, key=lambda k: criterion(y, ep[k][j]))
            phat = ep[k][j]
            res.append((criterion(y, phat), cfg, int(k), phat))
    return sorted(res, key=lambda x: x[0])


def train_committee(d, xz, elite, seed=2607, members=16):
    # Separate retraining on all current training rows; no validation data.
    r = np.arange(len(d))
    model = []
    phat = []
    for i, (_, cfg, epoch, _) in enumerate(elite):
        m = train_batch(
            d,
            [cfg],
            members,
            [(0, r, r)],
            [epoch],
            activation="relu",
            seed=seed + i,
            export=True,
        )
        model.append(m)
        if len(xz):
            phat.append(predict_cpu(m, xz))
    return model, np.array(phat)


def mlp_job(d, z, dest):
    import torch

    torch.set_float32_matmul_precision("high")
    xz = arrays(z)[0]
    arrays(d)[1]
    rng = np.random.default_rng(40193)
    stages = []
    sp = cv(len(d), 2)
    # Whole search is repeated independently on every outer training fold.
    ini = config_set(256, seed=23109)
    coarse = rank_net(d, ini, sp, 4, 4812, [24, 60, 120, 200], 96)
    stages.append([float(a[0]) for a in coarse])
    new = [evolve(coarse[i % 20][1], rng) for i in range(128)]
    newer = rank_net(d, new, sp, 4, 4812, [24, 60, 120, 200], 96)
    stages.append([float(a[0]) for a in newer])
    pool = sorted(coarse + newer, key=lambda e: e[0])[:32]
    refined = rank_net(
        d,
        [row[1] for row in pool],
        cv(len(d), 4),
        12,
        31171,
        [24, 40, 60, 90, 120, 160, 200],
        16,
    )
    stages.append([float(a[0]) for a in refined])
    elite = refined[:6]
    model, phat = train_committee(d, xz, elite)
    pred = {}
    if len(xz):
        pred["net_1"] = phat[0]
        pred["net_3"] = phat[:3].mean(0)
        pred["net_6"] = phat.mean(0)
    np.savez_compressed(
        dest / "internal.npz",
        groups=d.group.to_numpy(),
        pred=np.stack([k[3] for k in elite]),
    )
    write_json(
        dest / "selected.json",
        {
            "stages": stages,
            "elite": [
                {"cfg": cfg, "epoch": ep, "criterion": v} for v, cfg, ep, p in elite
            ],
        },
    )
    if not len(xz) or (z.split == "test").all() and len(z) == 20:
        import joblib

        joblib.dump(model, dest / "net.joblib", compress=3)
    write_json(dest / "test.json", {"group": z.group.to_numpy(), "pred": pred})


def main():
    import torch

    p = argparse.ArgumentParser()
    p.add_argument("--suite", default="pilot")
    p.add_argument("--kind", choices=["pso", "net"], required=True)
    p.add_argument("--parts", type=int, default=1)
    p.add_argument("--index", type=int, default=0)
    p.add_argument("--modes", nargs="+", default=["random", "pso", "hybrid"])
    a = p.parse_args()
    init_gpu()
    for i, (key, d, z) in enumerate(scenarios(a.suite)):
        if i % a.parts != a.index:
            continue
        dest = output(a.suite, key, a.kind)
        dest.mkdir(parents=True, exist_ok=True)
        if (dest / "test.json").exists():
            continue
        st = time.monotonic()
        assert set(d.group).isdisjoint(z.group)
        if a.kind == "pso":
            pso_job(d, z, dest, a.modes)
        else:
            mlp_job(d, z, dest)
        print(
            key,
            a.kind,
            "sec",
            round(time.monotonic() - st, 2),
            "MiB",
            torch.cuda.max_memory_allocated() // 2**20,
        )
    if a.parts == 1 and a.suite != "final":
        d, ps = collect(a.suite, [a.kind])
        print(
            report_cv(RES / a.suite / a.kind, arrays(d)[1], ps).to_string(index=False)
        )


if __name__ == "__main__":
    main()
