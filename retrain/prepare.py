"""Export full-data labels for refitting only. CV starts from raw observations."""

import numpy as np
import pandas as pd

from retrain.base import DATA, FIELDS, RESULTS, arr, csv, plans, read, write
from retrain.clean import MAIN, MAIN_POLICIES, VERSIONS, links, variants


def main():
    raw, d = read()
    x, y, n, med = arr(d)
    vs, rel = variants(x, y, n, med)
    w = links(x)
    np.fill_diagonal(w, 0)
    ledger = d[
        ["group", "members", "observations", *FIELDS, "n", "minimum", "maximum"]
    ].copy()
    ledger["target_original_m"] = y
    ledger["n_same_e"] = (w > 0).sum(1)
    ledger["adjustment_limit_m"] = 0.10 / np.sqrt(n)
    ledger["downweight_control"] = rel
    result = []
    for name in MAIN_POLICIES:
        adjusted = vs[name]
        tmp = d[["group", "members", *FIELDS, "n"]].copy()
        tmp["target_version"] = name
        tmp["x50_observed_mean_m"] = y
        tmp["x50_adjusted_m"] = adjusted
        delta = adjusted - y
        tmp["delta_m"] = delta
        tmp["weight"] = rel if name == "weighted" else 1.0
        if name in VERSIONS:
            csv(tmp, DATA / f"blast_{name}.csv")
        ledger[name + "_m"] = adjusted
        err = adjusted - (x[:, 6, None] == x[None, :, 6]) @ adjusted / (
            x[:, 6, None] == x[None, :, 6]
        ).sum(1)
        result.append(
            {
                "version": name,
                "groups": len(y),
                "modified": int((abs(delta) > 1.0e-10).sum()),
                "over_5cm": int((abs(delta) > 0.05 + 1e-12).sum()),
                "mean_adjust_m": np.mean(abs(delta)),
                "max_adjust_m": np.max(abs(delta)),
                "target_sd_m": adjusted.std(ddof=1),
                "within_e_sd_m": np.sqrt(
                    (err**2).sum() / (len(x) - len(np.unique(x[:, 6])))
                ),
                "neighbor_rms_m": np.sqrt(
                    (w * (adjusted[:, None] - adjusted) ** 2).sum() / w.sum()
                ),
            }
        )
    ledger["delta_m"] = vs[MAIN] - y
    ledger["at_bound"] = np.isclose(
        abs(ledger.delta_m), 0.10 / np.sqrt(n), atol=1.0e-10, rtol=0
    )
    csv(ledger, DATA / "all_adjustments.csv")
    raw["target_group_m"] = y[raw.group]
    raw["target_bounded_m"] = vs[MAIN][raw.group]
    raw["group_delta_m"] = raw.target_bounded_m - raw.target_group_m
    raw["event_delta_m"] = raw.target_bounded_m - raw.x50_m
    raw["repeat_count"] = n[raw.group].astype(int)
    csv(raw, DATA / "event_ledger_110.csv")
    sigma = np.sqrt(((raw.x50_m - raw.target_group_m) ** 2).sum() / (len(raw) - len(d)))
    info = pd.DataFrame(result)
    info["reduction_vs_original"] = 1 - info.within_e_sd_m / info.within_e_sd_m.iloc[0]
    csv(info, RESULTS / "dispersion.csv")
    z = []
    cases = plans(d)
    for i, (suite, r, f, t, v) in enumerate(cases):
        assert set(t).isdisjoint(v) and len(t) + len(v) == len(d)
        z.append(
            {
                "split": i,
                "suite": suite,
                "repeat": r,
                "fold": f,
                "train_n": len(t),
                "test_n": len(v),
                "train": "|".join(map(str, t)),
                "test": "|".join(map(str, v)),
            }
        )
    csv(pd.DataFrame(z), RESULTS / "splits.csv")
    write(
        RESULTS / "audit.json",
        {
            "records": len(raw),
            "conditions": len(d),
            "repeats": int((n > 1).sum()),
            "within_repeat_df": len(raw) - len(d),
            "pooled_within_sd_m": sigma,
            "tasks": len(cases),
            "clipped": int(ledger.at_bound.sum()),
            "n_eval": sum(len(v) for *_, v in cases),
        },
    )
    print("pooled repeat SD", sigma, "tasks", len(cases))
    print(
        info[
            [
                "version",
                "modified",
                "mean_adjust_m",
                "max_adjust_m",
                "within_e_sd_m",
                "reduction_vs_original",
            ]
        ]
        .round(5)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
