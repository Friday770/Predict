"""Write the explicit second bound on changes from measured condition means."""

import numpy as np
import pandas as pd

from poa_typical.base import csv, data, digest, write

from .base import HERE, OUT
from .bounded import bounded

PATH = OUT / "limited"


def adjust(df, train):
    cap = 0.03 / np.sqrt(df.n)
    u = bounded(df.y, df.typical, df.n)
    diff = u - df.y
    assert (diff.abs() <= cap + 1.0e-14).all()
    assert (abs(diff) <= abs(df.typical - df.y) + 1.0e-14).all()
    df["u"] = u.where(train)
    df["shift_from_mean_m"] = diff.where(train)
    df["bound_from_mean_m"] = cap.where(train)
    df["at_limit"] = (abs(0.70 * (df.typical - df.y)) >= cap).where(train)
    assert df.loc[~train, "u"].isna().all()
    return df


def run():
    raw, d, _x, _y, _n = data()
    inner = pd.read_csv(OUT / "inner.csv.gz")
    tab = pd.read_csv(OUT / "outer.csv.gz")
    x = ["u", "shift_from_mean_m", "bound_from_mean_m", "at_limit"]
    im = adjust(inner, inner.is_train == 1)
    om = adjust(tab, tab.role == "train")
    csv(
        im[["task", "repeat", "fold", "is_train", "group", "n", "y", "typical", *x]],
        PATH / "inner.csv.gz",
    )
    csv(om[["task", "role", "group", "n", "y", "typical", *x]], PATH / "outer.csv.gz")
    rows = []
    for key in ("full", "fixed"):
        ids = om[(om.role == "train") & (om.task == key)]
        a = d.merge(
            ids[["group", "typical", "mild", "aux_mixed", *x]],
            on="group",
            validate="one_to_one",
        )
        a = a.rename(columns={"split": "historical_split"})
        a["role"] = "train"
        csv(a, PATH / f"{key}_train_{len(a)}.csv")
        b = raw.merge(
            a[["group", "y", "n", "typical", "mild", "aux_mixed", *x]],
            on="group",
            validate="many_to_one",
        )
        csv(b, PATH / f"{key}_observations_{len(b)}.csv")
        for label in ["y", "typical", "mild", "aux_mixed", "u"]:
            shift = abs(a[label] - a.y)
            residual = a[label] - a.groupby("e_gpa")[label].transform("mean")
            rows.append(
                {
                    "task": key,
                    "label": label,
                    "n": len(a),
                    "mean_change": shift.mean(),
                    "max_change": shift.max(),
                    "within_e_sd": np.sqrt(
                        (residual**2).sum() / (len(a) - a.e_gpa.nunique())
                    ),
                    "above_direct_limit": int(
                        (shift > a.bound_from_mean_m + 1.0e-12).sum()
                    ),
                    "at_direct_limit": int(
                        np.isclose(
                            shift, a.bound_from_mean_m, atol=1.0e-12, rtol=0
                        ).sum()
                    ),
                }
            )
    result = pd.DataFrame(rows)
    csv(result, PATH / "dispersion.csv")
    stats = {
        k: {
            "training_rows": int(z.u.notna().sum()),
            "excluded_rows": int(z.u.isna().sum()),
            "max_abs_change": abs(z.shift_from_mean_m).max(),
        }
        for k, z in (("outer", om), ("inner", im))
    }
    stats["protocol_sha256"] = digest(HERE / "追补.md")
    write(PATH / "audit.json", stats)
    print(result.round(6).to_string(index=False))


if __name__ == "__main__":
    run()
