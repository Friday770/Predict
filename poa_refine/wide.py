"""Repeat calibration estimation without the rounded 78-case parameter centres."""

import argparse
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from poa_typical.base import write

from .adapt import configs
from .base import OUT, tasks
from .dev_adapt import GPU, eval_tensor
from .kernel_fit import join, trainpack
from .screen import smooth

WIDE = OUT / "wide"
ORDER = 15
SEED = 730291
TOP = 128


def design(name):
    m = configs(ORDER, "mono" if name == "mono" else "free", SEED)
    m[:, 21] = {"mono": 4, "flex": 3, "batch": 2}[name]
    m[:, 22] = 1.0
    return m


def wide_eval(prepared, torch, dev, batch):
    f, ok, weight, ops, truth, fall = join(prepared, torch, dev)
    res = [{} for _ in prepared]
    for name in ["mono", "flex", "batch"]:
        m = design(name)
        pieces = []
        for j in range(0, len(m), batch):
            params = torch.tensor(m[j : j + batch], dtype=torch.float32, device=dev)
            y = eval_tensor(params, f, ok, fall)
            if name == "batch":
                y = smooth(ops, y)
            pieces.append(((y - truth).square() @ weight).sqrt())
        losses = torch.cat(pieces, dim=0).cpu().numpy()
        assert np.isfinite(losses).all()
        for i in range(len(prepared)):
            best = np.argsort(losses[:, i], kind="stable")[:TOP]
            res[i][name] = {
                "params": np.median(m[best], axis=0),
                "indices": best,
                "scores": losses[best, i],
            }
    for item, v in zip(prepared, res, strict=True):
        key, ids = item[:2]
        write(WIDE / (key + ".json"), {"key": key, "ids": ids, "choices": v})


def run(n, batch, workers):
    start = time.monotonic()
    WIDE.mkdir(exist_ok=True, parents=True)
    jobs = [
        (key, t)
        for key, (t, _) in tasks().items()
        if not (WIDE / (key + ".json")).exists()
    ]
    if not jobs:
        return
    with ProcessPoolExecutor(workers) as pool:
        it = pool.map(trainpack, jobs)
        torch, dev, card = GPU()
        part = []
        for i, meta in enumerate(it, 1):
            part.append(meta)
            if len(part) == n or i == len(jobs):
                wide_eval(part, torch, dev, batch)
                print(
                    i,
                    "/",
                    len(jobs),
                    dev,
                    card,
                    "elapsed",
                    round(time.monotonic() - start, 1),
                    flush=True,
                )
                part.clear()
    write(
        WIDE / "protocol.json",
        {
            "seed": SEED,
            "order": ORDER,
            "top": TOP,
            "n": len(jobs),
            "device": dev,
            "card": card,
            "hardware": torch.cuda.get_device_name() if card is not None else "CPU",
            "max_mib": torch.cuda.max_memory_allocated() / 2**20
            if card is not None
            else 0,
            "seconds": time.monotonic() - start,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--block", type=int, default=8)
    p.add_argument("--batch", type=int, default=192)
    a = p.parse_args()
    run(a.block, a.batch, a.workers)
