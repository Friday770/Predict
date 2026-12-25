"""Prespecified matched geology ablations and paired train-only comparisons."""

import numpy as np
import pandas as pd

from common import arrays, load
from extra_folds import OUT, paired, save_results, tasks
from recipe import PRIOR, verify_inputs
from src.rock import COMPONENTS, apply, base_local, components
from weighted import CENTER, training

DEST = OUT / "rock"


def run():
    verify_inputs()
    d = load(False)
    ref = pd.read_csv(OUT / "hier_gp" / "predictions.csv")
    parts = []
    for i, (suite, r, _, t, v) in enumerate(tasks(d)):
        x, y = arrays(d.iloc[t])
        test = arrays(d.iloc[v])[0]
        model = training(x, y, d.n.to_numpy()[t], CENTER, PRIOR)
        z = paired(d, suite, r, t, v)
        z["split_id"] = i
        old = ref[ref.split_id == i].sort_values("group")
        np.testing.assert_array_equal(old.group, z.group)
        init = base_local(model, test)
        base = {"kernel": init, "equal": (old.xgb.to_numpy() + 2 * init) / 3}
        np.testing.assert_allclose(base["equal"], old.equal, atol=1e-10)
        pred, w = components(model, test)
        z["matched"] = w[:, 0].astype(bool)
        out = {}
        for key, fallback in base.items():
            out[key] = fallback
            all_pred = apply(pred, w, fallback)
            for j, amount in enumerate(["0", "1", "3", "avg"]):
                for k, kind in enumerate(COMPONENTS):
                    out[f"{key}_{amount}_{kind}"] = all_pred[:, j, k]
        parts.append(pd.concat([z, pd.DataFrame(out, index=z.index)], axis=1))
    tab = save_results(DEST, pd.concat(parts), list(out))
    return tab


if __name__ == "__main__":
    run()
