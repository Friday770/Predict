"""Test train-only target weighting against the unweighted blend, including tradeoffs."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from time import monotonic

import numpy as np
import pandas as pd

from bench import base
from common import RES, arrays, cv, features, load, scores
from ensemble import secondary_splits
from recipe import PRIOR, verify_inputs
from weighted import CENTER, predict_members, training

TILT = np.array([-0.5, -0.25, 0, 0.25, 0.5, 0.75, 1, 1.5])
DEST = RES / "exploratory" / "large"
THRESHOLD = 0.70


def variants(x, y, n, v):
    train = features(x, "phys")
    query = features(v, "phys")
    q = np.stack([CENTER, CENTER])
    q[0, 9] = 0
    output = []
    for gamma in TILT:
        weight = y**gamma
        weight /= weight.mean()
        m = training(x, y, n * weight ** (1 / CENTER[7]), q, PRIOR)
        c, t = predict_members(m, v)
        g = base("paper").fit(train, y, sample_weight=weight).predict(query)
        output.append((g + c + t) / 3)
    return np.stack(output)


def run(job):
    i, t, v = job
    path = DEST / "cache" / f"{i:03}.npz"
    if path.exists():
        return
    d = load(False)
    a = d.iloc[t]
    x, y = arrays(a)
    n = a.n.to_numpy()
    p = np.full((len(TILT), 5, len(t)), np.nan)
    for r, u, b in cv(len(t), 5, 62911):
        assert not np.isin(t[u], v).any() and not np.isin(t[u], t[b]).any()
        p[:, r, b] = variants(x[u], y[u], n[u], x[b])
    assert np.isfinite(p).all()
    err = p - y
    loss = (
        0.8 * np.sqrt((err**2).mean((1, 2)))
        + 0.2 * np.abs(err).mean((1, 2))
        + 0.002 * TILT**2
    )
    test = variants(x, y, n, arrays(d.iloc[v])[0])
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, t=t, v=v, weights=TILT, loss=loss, test=test)
    tmp.replace(path)


def measures(y, p):
    above = y > THRESHOLD
    estimate = p > THRESHOLD
    diff = p - y
    return {
        **scores(y, p),
        "large_rmse": np.mean(diff[above] ** 2) ** 0.5,
        "large_bias": np.mean(diff[above]),
        "rest_rmse": np.mean(diff[~above] ** 2) ** 0.5,
        "hit_fraction": estimate[above].mean(),
        "false_fraction": estimate[~above].mean(),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()
    verify_inputs()
    d = load(False)
    (DEST / "cache").mkdir(exist_ok=True, parents=True)
    cases = [(s, r, t, v) for s, r, t, v in secondary_splits(d) if len(v)]
    tasks = [(i, t, v) for i, (_, _, t, v) in enumerate(cases)]
    start = monotonic()
    with ProcessPoolExecutor(args.workers) as pool:
        for j, _ in enumerate(pool.map(run, tasks)):
            if j % 15 == 0:
                print(j, "of", len(tasks), "s", round(monotonic() - start, 1))
    rows = []
    details = []
    keys = [f"power_{g:g}" for g in TILT]
    for i, (s, r, t, v) in enumerate(cases):
        with np.load(DEST / "cache" / f"{i:03}.npz") as res:
            np.testing.assert_array_equal(res["t"], t)
            np.testing.assert_array_equal(res["v"], v)
            np.testing.assert_array_equal(res["weights"], TILT)
            predictions = res["test"]
            loss = res["loss"]
        winner = loss.argmin()
        tab = d.iloc[v][["group", "members", "x50_m"]].copy()
        tab["suite"] = s
        tab["repeat"] = r
        tab["split_id"] = i
        tab[keys] = predictions.T
        tab["nested_power"] = predictions[winner]
        rows.append(tab)
        details.extend(
            [
                {"split_id": i, "power": k, "inner_loss": a, "selected": j == winner}
                for j, (k, a) in enumerate(zip(TILT, loss))
            ]
        )
    frame = pd.concat(rows, ignore_index=True).sort_values(["suite", "repeat", "group"])
    old = pd.read_csv(RES / "exploratory" / "predictions.csv")
    np.testing.assert_allclose(frame.power_0, old.equal, rtol=0, atol=1e-10)
    assert not frame.duplicated(["suite", "repeat", "group"]).any()
    frame.to_csv(DEST / "predictions.csv", index=False)
    pd.DataFrame(details).to_csv(DEST / "inner.csv", index=False)
    result = []
    for s, a in frame.groupby("suite"):
        for k in [*keys, "nested_power"]:
            result.append(
                {
                    "suite": s,
                    "model": k,
                    **measures(a.x50_m.to_numpy(), a[k].to_numpy()),
                }
            )
    table = pd.DataFrame(result)
    table.to_csv(DEST / "metrics.csv", index=False)
    print(table[table.suite == "repeat"].round(6).to_string(index=False))


if __name__ == "__main__":
    main()
