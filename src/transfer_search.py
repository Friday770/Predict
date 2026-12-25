"""Can group-disjoint hyperparameter selection improve transfer to new domains?"""

import argparse

import numpy as np
import pandas as pd
import torch

from common import RES, arrays, cv, load, scores
from fit import device_setup
from pso import pso_predict, search_pso, verify
from recipe import verify_inputs

DEST = RES / "exploratory" / "transfer"


def hold_groups(d, col):
    if col == "random":
        return cv(len(d), 4)
    a = d[col].to_numpy()
    return [(0, np.where(a != g)[0], np.where(a == g)[0]) for g in sorted(np.unique(a))]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cpu", action="store_true")
    device = device_setup(parser.parse_args().cpu)
    verify_inputs()
    DEST.mkdir(parents=True, exist_ok=True)
    d = load(False)
    lines = []
    history = {}
    for domain in ["e_gpa", "source"]:
        for i, (_, t, v) in enumerate(hold_groups(d, domain)):
            train, test = d.iloc[t], d.iloc[v]
            assert set(train[domain]).isdisjoint(test[domain])
            old = arrays(test)[0]
            out = test[["group", "members", "x50_m", "e_gpa", "source"]].copy()
            out["domain"] = domain
            out["fold"] = i
            for inner in ("random", "e_gpa", "source"):
                sp = hold_groups(train, inner)
                q, p, h = search_pso(
                    train,
                    sp,
                    seed=10831,
                    groups=16,
                    pop=40,
                    steps=55,
                    device=device,
                    mode="hybrid",
                )
                verify(train, sp, q, p)
                pred = pso_predict(train, old, q)
                out[inner + "_inner"] = pred.mean(0)
                history[f"{domain}_{i}_{inner}"] = h
                history[f"q_{domain}_{i}_{inner}"] = q
            lines.append(out)
    z = pd.concat(lines, ignore_index=True)
    z.to_csv(DEST / "predictions.csv", index=False)
    np.savez_compressed(DEST / "search.npz", **history)
    table = []
    for domain, a in z.groupby("domain"):
        assert len(a) == a.group.nunique() == len(d)
        for inner in ["random", "e_gpa", "source"]:
            table.append(
                {
                    "outer": domain,
                    "inner": inner,
                    **scores(a.x50_m, a[inner + "_inner"]),
                }
            )
    df = pd.DataFrame(table)
    df.to_csv(DEST / "metrics.csv", index=False)
    print(df.round(5).to_string(index=False))
    if device == "cuda":
        print("peak MiB", torch.cuda.max_memory_allocated() // 2**20)


if __name__ == "__main__":
    main()
