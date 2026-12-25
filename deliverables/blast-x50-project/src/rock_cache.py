"""Build all inner cross-fitted bases, separately for each training partition."""

import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from time import monotonic

import numpy as np

from bench import base
from common import ROOT, arrays, cv, features, load
from extra_folds import OUT, tasks
from recipe import PRIOR, verify_inputs
from src.rock import base_local, support
from weighted import CENTER, training

DEST = OUT / "calibration_search"
REPS = 5


def design(x, y, n, v, g):
    m = training(x, y, n, CENTER, PRIOR)
    local = base_local(m, v)
    rocks, count = support(m, v)
    # Multiplying H/B by S/B only for the trend, not for computing distances.
    from src.rock import alternate

    alt = alternate(m, v)
    return np.column_stack([g, local, alt, count, rocks[:, :6]])


def stamp():
    h = hashlib.sha256()
    for key in ("rock", "rock_cache", "extra_folds", "bench"):
        h.update((ROOT / "src" / (key + ".py")).read_bytes())
    return h.hexdigest()


def partitions(d):
    return [*tasks(d), ("full", 0, 0, np.arange(len(d)), np.array([], int))]


def job(arg):
    idx, t, v, code, existing = arg
    file = DEST / "cache" / f"{idx:03}.npz"
    if file.exists():
        with np.load(file) as pack:
            if (
                pack["code"] == code
                and np.array_equal(t, pack["t"])
                and np.array_equal(v, pack["v"])
            ):
                return
    assert not set(t) & set(v)
    d = load(False)
    tr = d.iloc[t]
    x, y = arrays(tr)
    n = tr.n.to_numpy()
    test = arrays(d.iloc[v])[0]
    reuse = existing is not None
    if reuse:
        with np.load(existing) as old:
            assert np.array_equal(old["t"], t) and np.array_equal(old["v"], v)
            vals = old["inner_global"]
            estimate = old["outer_global"]
    inner = np.full((REPS, len(x), 10), np.nan)
    for r, a, b in cv(len(t), REPS, 62911):
        assert len(set(t[a]) & set(t[b])) == 0
        g = (
            vals[r, b]
            if reuse
            else base("paper")
            .fit(features(x[a], "phys"), y[a])
            .predict(features(x[b], "phys"))
        )
        inner[r, b] = design(x[a], y[a], n[a], x[b], g)
    assert np.isfinite(inner).all()
    if len(v):
        g = (
            estimate
            if reuse
            else base("paper")
            .fit(features(x, "phys"), y)
            .predict(features(test, "phys"))
        )
        outer = design(x, y, n, test, g)
    else:
        outer = np.empty((0, 10))
    tmp = file.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, t=t, v=v, code=code, inner=inner, outer=outer)
    tmp.replace(file)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=12)
    opts = p.parse_args()
    verify_inputs()
    (DEST / "cache").mkdir(parents=True, exist_ok=True)
    code = stamp()
    start = monotonic()
    prior = {}
    for file in sorted((OUT.parent / "cache").glob("*.npz")):
        with np.load(file) as old:
            prior[(tuple(old["t"]), tuple(old["v"]))] = file
    with ProcessPoolExecutor(opts.workers) as pool:
        jobs = [
            pool.submit(job, (i, t, v, code, prior.get((tuple(t), tuple(v)))))
            for i, (_, _, _, t, v) in enumerate(partitions(load(False)))
        ]
        for i, f in enumerate(as_completed(jobs)):
            f.result()
            if i % 20 == 0:
                print("Done", i + 1, "of", len(jobs), round(monotonic() - start, 1))
