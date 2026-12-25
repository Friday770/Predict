"""Prepare two-scale prediction basis for each validation split, without leakage."""

import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from time import monotonic

import numpy as np

from common import ROOT, arrays, cv, load
from material_cache import DEST, REPS, plans
from recipe import PRIOR, verify_inputs
from rock_cache import stamp
from src.material import branches
from weighted import CENTER, training

RHO = np.linspace(0.0, 1.0, 101)
TMP = ROOT / ".cache" / "material_basis"


def code_hash():
    h = hashlib.sha256(stamp().encode())
    for f in ["material", "material_cache", "material_basis"]:
        h.update((ROOT / "src" / (f + ".py")).read_bytes())
    return h.hexdigest()


def part(task):
    i, t, v, code = task
    dest = TMP / f"{i:03}.npz"
    inner = DEST / "cache" / f"{i:03}.npz"
    key = hashlib.sha256(code.encode() + inner.read_bytes()).hexdigest()
    if dest.exists():
        with np.load(dest) as f:
            if f["key"] == key:
                return
    d = load(False)
    x, y = arrays(d.iloc[t])
    n = d.n.to_numpy()[t]
    p = np.full((2, len(RHO), REPS, len(x)), np.nan)
    with np.load(inner) as pack:
        assert (
            np.array_equal(t, pack["t"])
            and np.array_equal(v, pack["v"])
            and pack["code"] == stamp()
        )
        tree = pack["inner"]
    for r, a, b in cv(len(x), REPS, 62911):
        assert not set(t[a]) & set(t[b]) and not set(t) & set(v)
        model = training(x[a], y[a], n[a], CENTER, PRIOR)
        p[:, :, r, :][:, :, b] = branches(model, x[b], tree[r, b], RHO)
    assert np.isfinite(p).all()
    tmp = dest.with_suffix(".tmp.npz")
    np.savez(tmp, p=p, key=key)
    tmp.replace(dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    verify_inputs()
    TMP.mkdir(exist_ok=True, parents=True)
    code = code_hash()
    start = monotonic()
    with ProcessPoolExecutor(args.workers) as pool:
        jobs = [
            pool.submit(part, (i, t, v, code))
            for i, (_, _, _, t, v) in enumerate(plans(load(False)))
        ]
        for i, j in enumerate(as_completed(jobs)):
            j.result()
            if i % 60 == 0:
                print(i + 1, "of", len(jobs), round(monotonic() - start, 1))
