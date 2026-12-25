"""Development check of focal monotonicity for fixed, known peer inputs."""

from itertools import product

import numpy as np
import pandas as pd

from poa_typical.base import csv, data, metrics

from .base import develop
from .development import DEV
from .direction import directed


def main():
    a = pd.read_csv(DEV / "presets.csv.gz")
    b = pd.read_csv(DEV / "rank_predictions.csv.gz")
    np.testing.assert_array_equal(a.group, b.group)
    src = {
        "mild": a.soft_tree,
        "paper": a.typ_tree,
        "raw_tree": a.raw_tree,
        "offset": a.offset,
        "mono": b["mono-typical-0.2-one"],
        "mono_mild": b["mono-mild-0.2-one"],
    }
    peers = {
        "mono": src["mono"],
        "material": a.raw_v2a,
        "trend": a.raw_trend,
        "old": a.v2,
        "flex": b["flex-mild-0.1-one"],
        "mix": b["flex-mixed-0.1-one"],
        "material_smooth": a.lite_v2a,
    }
    choices = list(product(src, peers))
    f = np.column_stack([src[i] for i, j in choices])
    h = np.column_stack([peers[j] for i, j in choices])
    rows = []
    for mode in ["geom", "flat"]:
        outs = []
        for (r, k, t, v), (_, grp) in zip(
            develop(), a.groupby(["repeat", "fold"]), strict=True
        ):
            q = data()[2][v]
            outs.append(directed(q, f[grp.index], h[grp.index], mode == "flat"))
        score = np.vstack(outs)
        for p, (i, j) in enumerate(choices):
            rows.append(dict(mode=mode, own=i, peer=j, **metrics(a.truth, score[:, p])))
    summary = pd.DataFrame(rows)
    csv(summary, DEV / "direction.csv")
    print(summary.nsmallest(8, "rmse").round(6).to_string(index=False))
    print(
        summary[summary["mode"] == "geom"]
        .pivot(index="own", columns="peer", values="rmse")
        .round(5)
        .to_string()
    )


if __name__ == "__main__":
    main()
