"""All joint slope controls are scored on identical untouched test responses."""

import numpy as np
import pandas as pd

from retrain.base import RESULTS, arr, csv, plans, read
from retrain.joint import fixed, grid, names
from retrain.metrics import aggregate, references
from retrain.strata import CLEANERS, adjust

DEST = RESULTS / "joint"
VERSIONS = ["observed", "slope_lite"]


def main():
    DEST.mkdir(exist_ok=True, parents=True)
    raw, d = read()
    x, y, n, _ = arr(d)
    splits = plans(d)[:-1]
    ref = references(d, splits)
    with np.load(RESULTS / "strata" / "predictions.npz") as pack:
        tree = pack["pred"][:, :, 0]
    rows = []
    offset = 0
    for *_, t, v in splits:
        a = adjust(x[t], y[t], n[t])
        part = []
        for name in VERSIONS:
            b = grid(
                x[t],
                a[name],
                n[t],
                x[v],
                tree[offset : offset + len(v), CLEANERS.index(name)],
            )
            part.append(np.column_stack([fixed(b), b]))
        rows.append(np.stack(part, axis=1))
        offset += len(v)
    p = np.concatenate(rows)
    methods = ["fixed"] + names()
    np.savez_compressed(
        DEST / "predictions.npz", pred=p, methods=methods, train_versions=VERSIONS
    )
    desc = pd.DataFrame(
        [{"train_version": ver, "model": m} for ver in VERSIONS for m in methods]
    )
    results = []
    for suite, f in ref.groupby("suite"):
        obs = (
            f[["group"]].assign(row=f.index).merge(raw[["group", "x50_m"]], on="group")
        )
        for key, true, ix in [
            ("observed", f.observed, f.index),
            ("event", obs.x50_m, obs.row),
        ]:
            z = desc.copy()
            z["suite"] = suite
            z["reference"] = key
            z[["rmse", "mae", "r2", "bias_m", "within_5cm"]] = aggregate(
                true.to_numpy(), p[ix].reshape(len(ix), -1)
            )
            results.append(z)
    tab = pd.concat(results, ignore_index=True)
    csv(tab, DEST / "metrics.csv")
    f = tab.query("suite=='five' and reference=='observed'")
    print(f.nsmallest(12, "rmse").round(6).to_string(index=False))
    print(
        tab.query(
            "suite in ['five','ten','near','replay'] and reference=='observed' and model=='fixed'"
        )
        .round(6)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
