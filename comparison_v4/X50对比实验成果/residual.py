"""Extend the historical two-stage model to the additional 100 folds."""

import argparse

from poa_typical import interval, point

from .common import FRESH, OUT, V4, check_input, tasks


def job(pair):
    key, name = pair
    assert key in FRESH and name in ("rq", "actual")
    interval.index = tasks
    point.ROOT = V4 / "reference"
    interval.ROOT = OUT / "interval"
    return interval.job((key, name, False))


if __name__ == "__main__":
    opt = argparse.ArgumentParser()
    opt.add_argument("--workers", type=int, default=6)
    args = opt.parse_args()
    check_input()
    point.run([(k, m) for k in FRESH for m in ("rq", "actual")], job, args.workers)
