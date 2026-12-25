"""Extend paper Table 3 comparisons with the exact same learner and POA search."""

import argparse
import os
from time import time

from poa_typical import benchmark, neural, point
from poa_typical.base import SEED, write

from .common import ABLATE, COMPARE, NEW, OUT, check_input, point_path, tasks


def job(pair):
    key, name = pair
    assert key in NEW
    # The V3 learner calls index() for the split only. V4 adds fresh splits.
    point.ROOT = OUT / "point"
    benchmark.index = tasks
    if name in ABLATE:
        return point.evaluate((key, name, SEED, False), tasks()[key])
    return benchmark.benchmark((key, name, False))


def bp(keys):
    neural.index = tasks
    neural.DEST = OUT / "point" / "bp"
    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        from src.select_gpu import choose

        gpu = choose()
        os.environ["CUDA_VISIBLE_DEVICES"] = "" if gpu is None else str(gpu)
    import torch

    torch.set_num_threads(1)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    meta = {
        "torch": str(torch.__version__),
        "visible": os.getenv("CUDA_VISIBLE_DEVICES"),
        "device": device,
        "name": torch.cuda.get_device_name() if device == "cuda" else "cpu",
        "start": time(),
        "space": neural.SPACE,
        "warm": neural.WARM,
        "seed": neural.INIT,
    }
    print(meta, flush=True)
    for key in keys:
        assert key in NEW
        try:
            neural.solve(key, device, False)
        except AssertionError as exc:
            # Keep the original CPU/GPU reproducibility bound. Only the FP64
            # replay discrepancy may trigger a full CPU re-search of that fold.
            if (
                device != "cuda"
                or not exc.args
                or not isinstance(exc.args[0], float)
                or exc.args[0] < 1e-7
            ):
                raise
            print("GPU/CPU replay difference; rerunning on CPU", key, exc.args[0])
            retry = neural.DEST / key / "gpu_recheck.json"
            write(
                retry,
                {
                    "task": key,
                    "gpu_max_delta": exc.args[0],
                    "tolerance": 1e-7,
                    "resolution": "independent CPU grid and POA",
                },
            )
            neural.solve(key, "cpu", False)
    meta["end"] = time()
    meta["peak_mib"] = (
        torch.cuda.max_memory_allocated() / 2**20 if device == "cuda" else 0
    )
    write(neural.DEST / "device.json", meta)
    print(meta)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="+", choices=COMPARE + ABLATE, required=True)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--stop", type=int)
    opt = ap.parse_args()
    check_input()
    keys = NEW[opt.start : opt.stop]
    jobs = [
        (k, m)
        for k in keys
        for m in opt.methods
        if not (point_path(k, m) / "best.json").exists()
    ]
    if not jobs:
        print("All requested point fits exist.")
    elif "bp" in opt.methods:
        assert opt.methods == ["bp"]
        bp([k for k, m in jobs])
    else:
        point.run(jobs, job, opt.workers)


if __name__ == "__main__":
    main()
