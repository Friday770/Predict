"""Refit previous POA baselines for the new splits without touching V3 artifacts."""

import argparse

from poa_refine.base import OUT, select, tasks
from poa_typical import point as old
from poa_typical.base import SEED


def job(args):
    key, kind = args
    assert key.startswith("fresh_")
    old.ROOT = OUT / "reference"
    return old.evaluate((key, kind, SEED, False), tasks()[key])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=24)
    opt = p.parse_args()
    old.run(
        [(k, m) for k in select(["fresh"]) for m in ["poa", "mixed"]], job, opt.workers
    )
