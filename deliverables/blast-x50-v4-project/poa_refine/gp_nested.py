"""Per-outer-fold Sobol search, estimated exclusively on 15 inner validation folds."""

import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from poa_typical.base import config, data, transform, typical, write
from poa_typical.baselines import PAPER
from poa_typical.point import fit_point, matrix
from src.select_gpu import choose

from .base import arrays, inner_sets, select, tasks
from .batch import forward
from .bounded import response
from .gp_engine import final
from .kriging import ROOT, calculate, grid

CACHE = ROOT / "nested"


def train(key):
    x = data()[2]
    ar = arrays(tasks()[key][0])

    def tree(tr, q):
        return (
            fit_point(matrix(transform(tr[0]), response(tr)), PAPER)
            .predict(matrix(transform(q)))
            .astype(float)
        )

    folds = []
    trees = []
    y = []
    for _, _, a, b in inner_sets(key):
        arr = arrays(a)
        folds.append((arr, x[b]))
        trees.append(tree(arr, x[b]))
        y.append(typical(b))
    return key, folds, np.concatenate(trees), np.concatenate(y), tree(ar, x)


def save(key, folds, tree, y, all_tree, matrix_gp, spec):
    assert np.isnan(matrix_gp).all(1).tolist() == np.isnan(matrix_gp).any(1).tolist()
    estimates = np.where(
        np.isnan(matrix_gp), tree[:, None], 0.80 * matrix_gp + 0.20 * tree[:, None]
    )
    start = 0
    for _, q in folds:
        cut = slice(start, start + len(q))
        estimates[cut] = forward(q, estimates[cut])
        start += len(q)
    assert start == len(y)
    loss = np.sqrt(((estimates - y[:, None]) ** 2).mean(0))
    top = np.argsort(loss, kind="stable")[:64]
    assert np.isfinite(loss).all()
    ids = tasks()[key][0]
    ar = arrays(ids)
    vals = final(ar, data()[2], spec[top])
    unseen = ~np.isin(data()[2][:, 6], ar[0][:, 6])
    np.testing.assert_array_equal(np.isnan(vals).any(1), unseen)
    dest = CACHE / (key + ".npz")
    tmp = dest.with_suffix(".pending.npz")
    np.savez_compressed(
        tmp,
        ids=ids,
        loss=loss,
        top=top,
        mu=vals,
        fixed=all_tree,
        y=y,
        cross=estimates[:, top].mean(1),
    )
    tmp.replace(dest)
    return key


def run(a):
    assert config(ROOT / "dev.json")["continue"]
    CACHE.mkdir(exist_ok=True, parents=True)
    names = select(a.suites)[a.start : a.stop]
    todo = [k for k in names if a.redo or not (CACHE / (k + ".npz")).exists()]
    if not todo:
        print("all cached", len(names))
        return
    start = time.monotonic()
    spec = grid()
    batches = [todo[i : i + a.block] for i in range(0, len(todo), a.block)]
    print("nested", len(todo), "block", a.block)
    # Workers fit only CPU trees. Start them before initializing the CUDA runtime.
    with ProcessPoolExecutor(a.workers) as pool:
        futures = {key: pool.submit(train, key) for b in batches[:2] for key in b}
        import torch

        torch.set_num_threads(3)
        card = choose()
        os.environ["CUDA_VISIBLE_DEVICES"] = "" if card is None else str(card)
        device = "cpu" if card is None else "cuda"
        ct = 0
        jobs = []
        for j, batch in enumerate(batches):
            if j + 2 < len(batches):
                for key in batches[j + 2]:
                    futures[key] = pool.submit(train, key)
            packed = [futures.pop(k).result() for k in batch]
            folds = [v for _, parts, _, _, _ in packed for v in parts]
            out = calculate(folds, spec, device, a.chunks)
            offset = 0
            for row in packed:
                size = len(row[2])
                jobs.append(
                    pool.submit(save, *row, out[offset : offset + size].copy(), spec)
                )
                offset += size
            assert offset == len(out)
            while len(jobs) > 2 * a.block:
                jobs.pop(0).result()
                ct += 1
            print(
                ct,
                "saved",
                batch[0],
                batch[-1],
                j + 1,
                "/",
                len(batches),
                round(time.monotonic() - start, 2),
            )
        for f in jobs:
            f.result()
            ct += 1
        assert ct == len(todo)
        write(
            ROOT / ("run_" + todo[0] + ".json"),
            {
                "card": card,
                "device": device,
                "tasks": todo,
                "draws": len(spec),
                "seconds": time.monotonic() - start,
                "chunks": a.chunks,
                "max_mib": torch.cuda.max_memory_allocated() / 2**20
                if card is not None
                else 0,
            },
        )
        print("completed", ct, time.monotonic() - start)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--block", type=int, default=6)
    p.add_argument("--chunks", type=int, default=256)
    p.add_argument("--suites", nargs="+", default=["all"])
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--stop", type=int)
    p.add_argument("--redo", action="store_true")
    run(p.parse_args())
