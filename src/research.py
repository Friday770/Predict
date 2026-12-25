"""Compare optimization procedures by nesting their searches inside development folds."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from time import monotonic

import numpy as np

from bench import base
from common import RES, arrays, cv, features, load, report_cv, write_json
from kernels import fitgp, infergp, search_gp
from tuning import fit, infer, search


def scenarios(suite):
    df = load(dev=suite == "pilot")
    if suite == "pilot":
        for i, (r, t, v) in enumerate(cv(len(df), 5, seed=12121)):
            yield f"pilot_{i:02}", df.iloc[t].copy(), df.iloc[v].copy()
    elif suite == "nested":
        for r in range(5):
            for k in range(5):
                val = df["outer_" + str(r)] == k
                yield f"nested_{r * 5 + k:02}", df[~val].copy(), df[val].copy()
    elif suite == "transfer":
        for group in sorted(df.source.unique()):
            val = df.source == group
            yield f"prefix_{group}", df[~val].copy(), df[val].copy()
    elif suite == "heldout":
        val = df.split == "test"
        yield "heldout", df[~val].copy(), df[val].copy()
    elif suite == "final":
        yield "final", df.copy(), df.iloc[:0].copy()
    else:
        raise ValueError(suite)


def output(suite, key, kind):
    return RES / suite / key / kind


def cpu_job(job):
    suite, key, d, z, family = job
    start = monotonic()
    dest = output(suite, key, family)
    x, y = arrays(d)
    xz = arrays(z)[0]
    n = d.n.to_numpy()
    med = d["median"].to_numpy()
    assert set(d.group).isdisjoint(z.group)
    dest.mkdir(exist_ok=True, parents=True)
    if family == "base":
        p = {}
        for name in ["paper", "XGB", "RF", "SVR", "CatBoost", "LightGBM", "ExtraTrees"]:
            view = "phys" if name == "paper" else "raw"
            model = base(name)
            model.fit(features(x, view), y)
            p[name] = np.maximum(model.predict(features(xz, view)), 0)
        p["Mean"] = np.full(len(z), y.mean())
        p["E-mean"] = np.array(
            [
                y[x[:, 6] == e].mean() if np.any(x[:, 6] == e) else y.mean()
                for e in xz[:, 6]
            ]
        )
        write_json(dest / "test.json", {"group": z.group.to_numpy(), "pred": p})
    else:
        gp = family == "gp"
        if gp:
            params, inner, values = search_gp(d, 350, 417, 3, False)
        else:
            params, inner, values = search(d, family, 72, 417, 3)
        top = values.argsort()[:8]
        test = []
        for k in top:
            cfg = params[k]
            if gp:
                hat = infergp(fitgp(x, y, n, cfg), xz)
            else:
                hat = infer(fit(family, cfg, x, y, n, med, seed=3201), cfg, xz)
            test.append(hat)
        test = np.array(test)
        pred = {family + "_1": test[0], family + "_8": test.mean(0)}
        np.savez_compressed(
            dest / "internal.npz",
            groups=d.group.to_numpy(),
            pred=inner[top],
            objective=values,
        )
        write_json(dest / "selected.json", [params[k] for k in top])
        write_json(dest / "test.json", {"group": z.group.to_numpy(), "pred": pred})
    print(key, family, round(monotonic() - start, 1), flush=True)


def collect(suite, fams):
    d = load(suite == "pilot")
    reps = 5 if suite in ["pilot", "nested"] else 1
    ps = {}
    for i, (key, t, z) in enumerate(scenarios(suite)):
        r = i // 5 if reps == 5 else 0
        for f in fams:
            jp = output(suite, key, f) / "test.json"
            row = json.loads(jp.read_text())
            assert np.array_equal(row["group"], z.group.to_numpy())
            for name, p in row["pred"].items():
                if name not in ps:
                    ps[name] = np.full((reps, len(d)), np.nan)
                pos = d.index.get_indexer(z.index)
                assert (pos >= 0).all() and np.isnan(ps[name][r, pos]).all()
                ps[name][r, pos] = p
    if suite == "heldout":
        ids = d.split == "test"
        d = d[ids]
        ps = {name: p[:, ids] for name, p in ps.items()}
    assert all(np.isfinite(p).all() for p in ps.values())
    return d, ps


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--suite", default="pilot")
    p.add_argument(
        "--families", nargs="+", default=["base", "xgb", "gp", "svr", "knn", "lgb"]
    )
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--force", action="store_true")
    a = p.parse_args()
    with ProcessPoolExecutor(a.workers) as pool:
        jobs = [
            pool.submit(cpu_job, (a.suite, k, d, z, f))
            for f in a.families
            for k, d, z in scenarios(a.suite)
            if a.force or not (output(a.suite, k, f) / "test.json").exists()
        ]
        for job in as_completed(jobs):
            job.result()
    d, ps = collect(a.suite, a.families)
    print(report_cv(RES / a.suite / "cpu", arrays(d)[1], ps).to_string(index=False))


if __name__ == "__main__":
    main()
