"""Nested cross-predictions for a two-response, five-factor mixture."""

import argparse
import hashlib
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from retrain.base import HERE, RESULTS, arr, plans, read, write
from retrain.crossfit import REPS, inner_plan, stamp
from retrain.crossfit import TARGET as FIRST
from retrain.methods import booster, six
from retrain.power import ANCHOR, alternatives, weights
from retrain.strata import adjust

DEST = RESULTS / "factors"


def signature():
    p = hashlib.sha256(stamp().encode())
    for stem in ["factors", "strata", "power"]:
        p.update((HERE / (stem + ".py")).read_bytes())
    return p.hexdigest()


def pair(x, y, n, v, g):
    ys = adjust(x, y, n)["slope_lite"]
    est = booster().fit(six(x), ys).predict(six(v)).astype(float)
    mat = np.column_stack([alternatives(x, y, n, v, g), alternatives(x, ys, n, v, est)])
    assert np.all(np.isfinite(mat))
    return mat


def worker(job):
    i, key, a, b, x, y, n, v, sign = job
    file = DEST / f"{i:03}.npz"
    if file.is_file():
        with np.load(file) as cached:
            if (
                cached["sign"] == sign
                and np.array_equal(cached["train"], a)
                and np.array_equal(cached["test"], b)
            ):
                return i
    with np.load(FIRST / f"{i:03}.npz") as old:
        assert (
            old["stamp"] == stamp()
            and np.array_equal(old["t"], a)
            and np.array_equal(old["v"], b)
        )
        initial = old["inner"][:, :, 0, 2]
        check = old["outer"][:, 0, 2]
    inputs = np.empty((REPS, len(x), 32))
    counts = np.zeros((REPS, len(x)), int)
    for r, t, k in inner_plan(x[:, 6], key):
        inputs[r, k] = pair(x[t], y[t], n[t], x[k], initial[r, k])
        counts[r, k] += 1
    assert (counts == 1).all()
    final = pair(x, y, n, v, check) if len(v) else np.zeros((0, 32))
    tmp = file.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, inner=inputs, outer=final, sign=sign, train=a, test=b)
    tmp.replace(file)
    return i


def run(workers):
    DEST.mkdir(exist_ok=True, parents=True)
    _raw, d = read()
    x, y, n, _ = arr(d)
    jobs = plans(d)
    sign = signature()
    start = time.monotonic()
    items = [
        (i, key, t, v, x[t], y[t], n[t], x[v], sign)
        for i, (key, _, _, t, v) in enumerate(jobs)
    ]
    with ProcessPoolExecutor(workers) as pool:
        for j, z in enumerate(pool.map(worker, items)):
            assert j == z
            if (j + 1) % 50 == 0:
                print(
                    j + 1,
                    "/",
                    len(items),
                    "elapsed",
                    round(time.monotonic() - start, 2),
                )
    with np.load(RESULTS / "power" / "predictions.npz") as s:
        names = s["methods"].tolist()
        obs = s["pred"][:, 0, names.index("z_weak_weak")]
        new = s["pred"][:, 3, names.index("zh_weak_flat")]
    pp = []
    for i in range(len(items)):
        with np.load(DEST / f"{i:03}.npz") as z:
            pp.append(z["outer"])
    m = np.concatenate(pp)
    np.testing.assert_allclose(
        obs, m @ weights(np.array([0, 0, 0, 1, 0.5])), atol=1e-11, rtol=0
    )
    np.testing.assert_allclose(
        new, m @ weights(np.array([1, 1, 0, 0, 0.5])), atol=1e-11, rtol=0
    )
    write(
        DEST / "run.json",
        {
            "workers": workers,
            "code": sign,
            "jobs": len(items),
            "centre": ANCHOR,
            "seconds": time.monotonic() - start,
            "tree_fits": sum(
                sum(1 for _ in inner_plan(x[t, 6], key)) + int(len(v) > 0)
                for key, _, _, t, v in jobs
            ),
        },
    )
    print("finished", round(time.monotonic() - start, 2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--workers", type=int, default=24)
    run(cli.parse_args().workers)
