"""Re-estimate calibration weights from the current outer training split alone."""

import argparse
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from poa_typical.base import data, group, inner, typical, write

from .base import OUT, arrays, develop, select, tasks
from .batch import operators
from .candidates import DIRECTIONS, grid
from .dev_adapt import GPU, eval_tensor, pack
from .local import responses
from .screen import smooth

FOLDER = OUT / "kernel"
KEEP = 256


def trainpack(args):
    task, ids = args
    seg = {}
    count = 0
    truth = []
    folds = []
    fb = []
    for _, _, a, b in inner(ids, near=group(task) == "near"):
        x, y, n, r, h = arrays(a)
        q = data()[2][b]
        labels = responses(x, y, n, r, h)
        # Common fallback only for the score, when E is absent. It is constant across candidates.
        fall = np.full(len(b), h.mean())
        folds.append((q, x, n, labels, fall))
        fb.append(fall)
        truth.append(typical(b))
        for rows, mat in operators(q):
            seg.setdefault(rows.shape[1], []).append((count + rows, mat))
        count += len(b)
    assert count == 3 * len(ids)
    f, ok = pack(folds)
    return task, ids, f, ok, seg, np.concatenate(truth), np.concatenate(fb)


def join(prepared, torch, dev):
    size = max(z[2].shape[1] for z in prepared)
    total = sum(len(z[2]) for z in prepared)
    features = np.zeros((total, size, 19))
    groupcols = np.zeros((len(prepared), total))
    mask = np.zeros((total, size), bool)
    segments = {}
    pos = 0
    for i, (task, ids, f, ok, seg, truth, fb) in enumerate(prepared):
        end = pos + len(f)
        features[pos:end, : f.shape[1], :] = f
        mask[pos:end, : f.shape[1]] = ok
        groupcols[i, pos:end] = 1 / len(f)
        for s, values in seg.items():
            segments.setdefault(s, []).extend((pos + rows, mat) for rows, mat in values)
        pos = end

    def tensor(a):
        return torch.tensor(a, dtype=torch.float32, device=dev)

    ops = [
        (
            torch.as_tensor(np.vstack([j[0] for j in s]), device=dev),
            tensor(np.vstack([j[1] for j in s])),
        )
        for s in segments.values()
    ]
    return (
        tensor(features.transpose(2, 0, 1)).contiguous(),
        torch.as_tensor(mask, device=dev),
        tensor(groupcols.T),
        ops,
        tensor(np.concatenate([z[-2] for z in prepared])),
        tensor(np.concatenate([z[-1] for z in prepared])),
    )


def fit(prepared, arrays, modes, order, batch, torch, dev, dest):
    f, ok, measure, ops, y, fall = arrays
    for mode in modes:
        params = grid(mode, order)
        pieces = []
        for j in range(0, len(params), batch):
            cfg = torch.tensor(params[j : j + batch], device=dev, dtype=torch.float32)
            value = eval_tensor(cfg, f, ok, fall)
            stack = torch.stack([value, smooth(ops, value)])
            res = stack - y
            rmse = (res.square() @ measure).sqrt()
            mae = res.abs() @ measure
            pieces.append(torch.stack([rmse, mae], -1))
        loss = torch.cat(pieces, dim=1).cpu().numpy()
        for i, (task, ids, *_) in enumerate(prepared):
            out = dest / mode / (task + ".npz")
            out.parent.mkdir(parents=True, exist_ok=True)
            err = loss[:, :, i]
            score = 0.9 * err[:, :, 0] + 0.1 * err[:, :, 1]
            order_ix = np.argsort(score, axis=1, kind="stable")[:, :KEEP]
            tmp = out.with_suffix(".tmp.npz")
            np.savez_compressed(
                tmp,
                ids=ids,
                top=order_ix,
                scores=np.take_along_axis(err, order_ix[:, :, None], axis=1),
                order=order,
            )
            tmp.replace(out)


def run(devonly, workers, order, modes, suites, poolsize, batch, redo):
    start = time.monotonic()
    path = FOLDER / ("dev" if devonly else "nested")
    if devonly:
        jobs = [(f"dev_{r:02}_{k}", a) for r, k, a, _ in develop()]
    else:
        jobs = [(key, tasks()[key][0]) for key in select(suites)]
    path.mkdir(parents=True, exist_ok=True)
    jobs = [
        j
        for j in jobs
        if redo or not all((path / m / (j[0] + ".npz")).exists() for m in modes)
    ]
    if not jobs:
        print("cached")
        return
    with ProcessPoolExecutor(workers) as pool:
        prepared = (
            pool.map(trainpack, jobs, buffersize=32)
            if __import__("sys").version_info >= (3, 14)
            else pool.map(trainpack, jobs)
        )
        torch, dev, card = GPU()
        bundles = []
        for i, h in enumerate(prepared, 1):
            bundles.append(h)
            if i == len(jobs) or len(bundles) == poolsize:
                fit(
                    bundles,
                    join(bundles, torch, dev),
                    modes,
                    order,
                    batch,
                    torch,
                    dev,
                    path,
                )
                bundles.clear()
                print(
                    i,
                    "/",
                    len(jobs),
                    dev,
                    card,
                    "seconds",
                    round(time.monotonic() - start, 1),
                )
    write(
        path / ("run_" + "_".join(modes) + ".json"),
        {
            "power": order,
            "modes": modes,
            "n": len(jobs),
            "tasks": [s[0] for s in jobs],
            "device": dev,
            "card": card,
            "hardware": torch.cuda.get_device_name() if card is not None else "CPU",
            "max_mib": torch.cuda.max_memory_allocated() / 2**20
            if card is not None
            else 0,
            "seconds": time.monotonic() - start,
            "seed": 654210,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dev", action="store_true")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--order", type=int, default=13)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--pool", type=int, default=8)
    p.add_argument("--modes", nargs="+", default=DIRECTIONS)
    p.add_argument("--suites", nargs="+", default=["all"])
    p.add_argument("--redo", action="store_true")
    a = p.parse_args()
    run(a.dev, a.workers, a.order, a.modes, a.suites, a.pool, a.batch, a.redo)
