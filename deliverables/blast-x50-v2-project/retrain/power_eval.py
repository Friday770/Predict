"""Pure prior ablation. Reuse only predictions made on the identical folds."""

import numpy as np
import pandas as pd

from retrain.base import RESULTS, arr, csv, plans, read
from retrain.metrics import aggregate, references
from retrain.power import names, tests
from retrain.strata import CLEANERS, adjust

DEST = RESULTS / "power"


def run():
    DEST.mkdir(exist_ok=True, parents=True)
    raw, d = read()
    x, y, n, _ = arr(d)
    splits = plans(d)[:-1]
    ref = references(d, splits)
    with np.load(RESULTS / "strata" / "predictions.npz") as a:
        assert list(a["train_versions"]) == CLEANERS and list(a["methods"][:2]) == [
            "xgb",
            "material",
        ]
        expect = a["pred"][:, :, :2]
    z = np.zeros((*expect.shape[:2], len(names())))
    offset = 0
    for *_, t, v in splits:
        ids = slice(offset, offset + len(v))
        a = adjust(x[t], y[t], n[t])
        for j, k in enumerate(CLEANERS):
            z[ids, j] = tests(x[t], a[k], n[t], x[v], expect[ids, j, 0])
        offset += len(v)
    np.testing.assert_allclose(
        z[:, :, names().index("z_weak_weak")], expect[:, :, 1], rtol=0, atol=1e-10
    )
    np.savez_compressed(
        DEST / "predictions.npz", pred=z, methods=names(), train_versions=CLEANERS
    )
    result = []
    for suite, tab in ref.groupby("suite"):
        obs = (
            tab[["group"]]
            .assign(row=tab.index)
            .merge(raw[["group", "x50_m"]], on="group")
        )
        for target, ix, y in [
            ("observed", tab.index, tab.observed.values),
            ("event", obs.row, obs.x50_m.values),
        ]:
            values = z[ix].reshape(len(ix), -1)
            detail = pd.DataFrame(
                [
                    {
                        "suite": suite,
                        "reference": target,
                        "train_version": k,
                        "model": m,
                    }
                    for k in CLEANERS
                    for m in names()
                ]
            )
            detail[["rmse", "mae", "r2", "bias_m", "within_5cm"]] = aggregate(y, values)
            result.append(detail)
    q = pd.concat(result, ignore_index=True)
    csv(q, DEST / "metrics.csv")
    f = q.query("suite=='five' and reference=='observed'")
    print(f.nsmallest(12, "rmse").round(6).to_string(index=False))
    print(f.nsmallest(8, "mae").round(6).to_string(index=False))
    print(
        f[(f.train_version == "observed") & f.model.str.startswith("z_")]
        .round(6)
        .to_string(index=False)
    )


if __name__ == "__main__":
    run()
