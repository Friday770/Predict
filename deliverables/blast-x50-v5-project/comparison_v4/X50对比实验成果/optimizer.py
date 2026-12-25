"""Search only on inner losses. Fit each unique winning code from scratch for the outer fold."""

import argparse
from time import monotonic

import numpy as np
import pandas as pd

from poa_refine.base import arrays
from poa_refine.learner import design
from poa_typical.base import SEED, config, csv, data, transform
from poa_typical.pelican import SPACE, params
from poa_typical.point import fit_point, matrix, run

from .common import OUT, PRIOR, check_input, point_path, tasks
from .grid import MODELS, surface
from .search import BUDGETS, METHODS, SEEDS, sequence

DEST = OUT / "optimizer"


def search_fold(args):
    key, model, seed = args
    folder = DEST / model / key
    file = folder / f"{seed}.npz"
    if file.exists():
        return key, model, seed, "cached"
    folder.mkdir(parents=True, exist_ok=True)
    go = monotonic()
    mat = surface(key, model)
    losses = mat.mean(axis=1)
    codes = np.stack([sequence(m, losses, seed) for m in METHODS])
    assert np.all(codes[:, :12] == codes[0, :12])
    if seed == SEED:
        old = pd.read_csv(point_path(key, model) / "trace.csv")
        np.testing.assert_array_equal(codes[0], old.code)
        if model == "poa":
            from .common import V3

            alt = pd.read_csv(V3 / "point" / "diverse" / key / "trace.csv")
            np.testing.assert_array_equal(codes[1], alt.code)
    dest = file.with_suffix(".tmp.npz")
    np.savez_compressed(
        dest, codes=codes, loss=losses[codes], seed=seed, methods=METHODS
    )
    dest.replace(file)
    return key, model, seed, round(monotonic() - go, 1)


def winners(key, kind):
    limits = BUDGETS
    rows = []
    tab = surface(key, kind).mean(axis=1)
    best = int(tab.argmin())
    for seed in SEEDS:
        with np.load(DEST / kind / key / f"{seed}.npz", allow_pickle=False) as trace:
            codes = trace["codes"]
            loss = trace["loss"]
            assert (
                list(trace["methods"]) == list(METHODS) and int(trace["seed"]) == seed
            )
            np.testing.assert_allclose(tab[codes], loss, rtol=0, atol=1e-14)
        assert np.all(codes[:, :12] == codes[0, :12])
        for i, name in enumerate(METHODS):
            assert len(set(codes[i])) == len(codes[i]) == 240
            for n in limits:
                j = int(loss[i, :n].argmin())
                rows.append(
                    {
                        "task": key,
                        "model": kind,
                        "seed": seed,
                        "method": name,
                        "budget": n,
                        "step": j + 1,
                        "code": int(codes[i, j]),
                        "loss": loss[i, j],
                        "best_grid": tab[best],
                        "grid_code": best,
                        "gap_mm": 1000 * (loss[i, j] - tab[best]),
                        "optimal": (loss[i, j] - tab[best] < 1e-12),
                    }
                )
    return pd.DataFrame(rows)


def replay(pair):
    key, kind = pair
    folder = DEST / kind / key
    picked = winners(key, kind)
    codes = sorted(set(picked.code) | set(picked.grid_code))
    t, v = tasks()[key]
    x = data()[2]
    z = transform(x)
    a = arrays(t)
    target = a[3] if kind == "poa" else a[4]
    d = matrix(z[t], target)
    test = matrix(z)
    rules = (
        [(ix, design("batch", a, x[ix])) for ix in (t, v)] if kind == "batch" else []
    )
    preds = []
    for code in codes:
        p = fit_point(d, params(SPACE, code)).predict(test).astype(float)
        for ids, rule in rules:
            p[ids] = rule.restore(p[ids])
        preds.append(p)
    scores = pd.DataFrame(np.array(preds).T, columns=[str(c) for c in codes])
    old = point_path(key, kind)
    poa_win = int(
        picked[
            (picked.seed == SEED) & (picked.method == "POA") & (picked.budget == 240)
        ].code.iloc[0]
    )
    assert poa_win == config(old / "best.json")["code"]
    np.testing.assert_allclose(
        scores[str(poa_win)],
        pd.read_csv(old / "pred.csv").prediction,
        rtol=0,
        atol=1e-12,
    )
    scores.insert(0, "group", np.arange(98))
    scores.insert(1, "role", np.where(np.isin(np.arange(98), t), "train", "test"))
    csv(scores, folder / "outer.csv.gz")
    csv(picked, folder / "selected.csv.gz")
    return key, kind, len(codes)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--keys", nargs="+", default=PRIOR)
    parser.add_argument("--models", nargs="+", default=MODELS)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--replay-only", action="store_true")
    opt = parser.parse_args()
    check_input()
    pairs = [(k, m) for k in opt.keys for m in opt.models]
    if not opt.replay_only:
        run(
            [
                (k, m, s)
                for k, m in pairs
                for s in SEEDS
                if not (DEST / m / k / f"{s}.npz").exists()
            ],
            search_fold,
            opt.workers,
        )
    run(pairs, replay, opt.workers)


if __name__ == "__main__":
    main()
