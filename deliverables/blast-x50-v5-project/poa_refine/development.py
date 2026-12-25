"""Development only. The 20 historically held-out conditions do not participate."""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from poa_typical.base import csv, data, index, metrics, typical
from poa_typical.baselines import COEFS, PAPER
from retrain.batch_mix import predict_parts
from retrain.strata import adjust

from .base import OUT, arrays, develop
from .batch import forward
from .learner import block, estimate

DEV = OUT / "development"


def one(fold):
    r, k, t, b = fold
    ar = arrays(t)
    x, y, n, a, h = ar
    q = data()[2][b]
    truth = typical(b)
    raw = data()[3][b]
    np.testing.assert_allclose(forward(q, raw), truth, atol=1e-14, rtol=0)
    out = {}
    pair = []
    for name, v in [
        ("raw", y),
        ("typ", a),
        ("mix", 0.7 * a + 0.3 * y),
        ("soft", h),
        ("lite", adjust(x, y, n)["slope_lite"]),
    ]:
        _, tree, _est = estimate(block("mild", (x, y, n, a, v), q), PAPER)
        bases = predict_parts(x, v, n, q, tree)
        if name in ["raw", "typ"]:
            pair.append(bases)
        for j, tag in enumerate(
            ["v2a", "lin", "tree", "mean", "median", "local", "trend"]
        ):
            out[name + "_" + tag] = bases[:, j]
        out[name + "_combo"] = bases @ COEFS.reshape(2, -1).sum(0)
    out["v2"] = np.column_stack(pair) @ COEFS
    out["offset"] = estimate(block("eprior", ar, q), PAPER)[-1]
    sm = forward(q, np.column_stack(list(out.values())))
    out.update({f"joint_{name}": v for name, v in zip(list(out), sm.T, strict=True)})
    out["cross"] = 0.70 * out["joint_raw_v2a"] + 0.30 * out["v2"]
    return pd.DataFrame(
        dict(
            repeat=r,
            fold=k,
            group=b,
            truth=truth,
            y=raw,
            e=q[:, 6],
            batch_e=(q[:, None, 6] == q[None, :, 6]).sum(1),
            **out,
        )
    )


def run():
    DEV.mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(8) as pool:
        z = pd.concat(pool.map(one, develop()), ignore_index=True)
    assert not np.isin(z.group, index()["fixed"][1]).any()
    csv(z, DEV / "presets.csv.gz")
    rows = []
    for target in ["truth", "y"]:
        for m in z.columns[7:]:
            rows.append(dict(target=target, name=m, **metrics(z[target], z[m])))
    f = pd.DataFrame(rows)
    csv(f, DEV / "presets_metrics.csv")
    print(f[f.target == "truth"].nsmallest(18, "rmse").round(5).to_string(index=False))
    print(
        f.loc[
            (f.target == "truth")
            & f.name.isin(["v2", "offset", "soft_tree", "typ_tree", "mix_tree"])
        ]
        .round(5)
        .to_string(index=False)
    )
    print(f[f.target == "y"].nsmallest(5, "rmse").round(5).to_string(index=False))
    for m in ["v2", "joint_raw_v2a", "cross", "typ_tree"]:
        h = z.assign(sq=(z[m] - z.truth) ** 2, ae=abs(z[m] - z.truth))
        tab = h.groupby("e").agg(sq=("sq", "sum"), mae=("ae", "mean"), n=("ae", "size"))
        print(
            m,
            (
                tab.assign(fraction=tab.sq / tab.sq.sum(), rmse=(tab.sq / tab.n) ** 0.5)
            ).round(4),
        )


if __name__ == "__main__":
    run()
