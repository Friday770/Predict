"""Separate outer/inner predictions of the fixed constrained XGBoost comparator."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from time import monotonic

import numpy as np
from sklearn.model_selection import KFold

from bench import base
from common import arrays, cv, features, load
from extra_folds import OUT
from recipe import verify_inputs
from rock_cache import DEST as OLD
from rock_cache import partitions, stamp

DEST = OUT / "material"
REPS = 5


def plans(d):
    jobs = partitions(d)
    for nf in (3, 10):
        for r in range(20):
            for i, (a, b) in enumerate(
                KFold(nf, shuffle=True, random_state=612071 + r).split(d)
            ):
                jobs.append((f"fold{nf}", r, i, a, b))
    return jobs


def job(item):
    i, t, v, code = item
    assert not set(t) & set(v)
    dest = DEST / "cache" / f"{i:03}.npz"
    if dest.exists():
        with np.load(dest) as f:
            if (
                np.array_equal(t, f["t"])
                and np.array_equal(v, f["v"])
                and f["code"] == code
            ):
                return
    old = OLD / "cache" / f"{i:03}.npz"
    if old.exists():
        with np.load(old) as f:
            assert (
                np.array_equal(t, f["t"])
                and np.array_equal(v, f["v"])
                and f["code"] == code
            )
            inner = f["inner"][:, :, 0]
            outer = f["outer"][:, 0]
    else:
        d = load(False)
        x, y = arrays(d.iloc[t])
        f = features(x, "phys")
        inner = np.full((REPS, len(x)), np.nan)
        for r, a, b in cv(len(t), REPS, 62911):
            assert not set(t[a]) & set(t[b])
            inner[r, b] = base("paper").fit(f[a], y[a]).predict(f[b])
        outer = (
            base("paper")
            .fit(f, y)
            .predict(features(arrays(d.iloc[v])[0], "phys"))
            .astype(float)
        )
    assert np.isfinite(inner).all()
    tmp = dest.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, t=t, v=v, code=code, inner=inner, outer=outer)
    tmp.replace(dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=12)
    opts = p.parse_args()
    verify_inputs()
    (DEST / "cache").mkdir(parents=True, exist_ok=True)
    code = stamp()
    start = monotonic()
    with ProcessPoolExecutor(opts.workers) as pool:
        jobs = [
            pool.submit(job, (i, t, v, code))
            for i, (_, _, _, t, v) in enumerate(plans(load(False)))
        ]
        for i, f in enumerate(as_completed(jobs)):
            f.result()
            if i % 60 == 0:
                print("Done", i + 1, "of", len(jobs), round(monotonic() - start, 1))
