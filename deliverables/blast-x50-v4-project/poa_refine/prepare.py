"""Save the unchanged scoring labels and the fold-specific training responses."""

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from poa_typical.base import HASH, csv, data, digest, write
from poa_typical.base import OUT as OLD

from .base import HERE, MODELS, OUT, arrays, inner_sets, tasks


def one(key):
    t, v = tasks()[key]
    _raw, d, _x, _y, _n = data()
    assert len(np.intersect1d(t, v)) == 0
    if key == "fixed":
        assert np.array_equal(d.loc[d.split.eq("test"), "group"].to_numpy(), v)
    parts = []
    for role, ids in [("train", t), ("test", v)]:
        if not len(ids):
            continue
        tx, ty, tn, a, h = arrays(ids)
        tab = d.iloc[ids][["group", "members", "n", "source", "e_gpa", "y"]].copy()
        tab["typical"] = a
        tab["delta_m"] = a - ty
        tab["batch_E"] = tab.groupby("e_gpa").y.transform("size")
        tab["role"] = role
        tab["task"] = key
        if role == "train":
            tab["mild"] = h
            tab["extra_m"] = h - a
            tab["mild_minus_mean_m"] = h - ty
            tab["bound_m"] = 0.03 / np.sqrt(tn)
            tab["limited"] = abs(a - ty) > 0.1 / np.sqrt(tn) + 1e-14
            tab["aux_mixed"] = 0.7 * a + 0.3 * ty
            assert (abs(h - a) <= tab.bound_m + 2e-15).all()
            assert np.all(abs(h - ty) <= abs(a - ty) + 1.0e-14)
        parts.append(tab)
    outer = pd.concat(parts, ignore_index=True)
    if key in ["full", "fixed"]:
        dest = MODELS / key
        dest.mkdir(exist_ok=True, parents=True)
        tx, ty, tn, a, h = arrays(t)
        np.savez_compressed(dest / "centres.npz", x=tx, y=ty, n=tn, a=a, h=h)
    mats = []
    for r, k, a, b in inner_sets(key):
        assert len(np.intersect1d(a, b)) == 0
        assert np.array_equal(np.sort(np.r_[a, b]), t)
        for role, ids in [("train", a), ("valid", b)]:
            _, yy, nt, ref, h = arrays(ids)
            mat = np.column_stack(
                [
                    np.full(len(ids), r),
                    np.full(len(ids), k),
                    np.full(len(ids), int(role == "train")),
                    ids,
                    yy,
                    nt,
                    ref,
                    h if role == "train" else np.full_like(h, np.nan),
                    0.7 * ref + 0.3 * yy
                    if role == "train"
                    else np.full_like(h, np.nan),
                ]
            )
            mats.append(mat)
    return key, outer, np.vstack(mats)


def dispersion(df, name):
    stats = []
    for key in ["y", "typical", "mild", "aux_mixed"]:
        if key not in df or df[key].isna().all():
            continue
        delta = abs(df[key] - df.y)
        cen = df.groupby("e_gpa")[key].transform("mean")
        inner = np.sqrt(((df[key] - cen) ** 2).sum() / (len(df) - df.e_gpa.nunique()))
        stats.append(
            {
                "scope": name,
                "form": key,
                "n": len(df),
                "sd": df[key].std(),
                "within_e_sd": inner,
                "delta_mean": delta.mean(),
                "delta_max": delta.max(),
                "extra_vs_typical_mean": abs(df[key] - df.typical).mean(),
                "extra_vs_typical_max": abs(df[key] - df.typical).max(),
                "capped": (df.limited.eq(True)).sum() if key == "mild" else 0,
            }
        )
    return stats


def main(workers):
    with ProcessPoolExecutor(workers) as pool:
        rows = list(pool.map(one, tasks()))
    mats = []
    for k, _, a in rows:
        r = pd.DataFrame(
            a,
            columns=[
                "repeat",
                "fold",
                "is_train",
                "group",
                "y",
                "n",
                "typical",
                "mild",
                "aux_mixed",
            ],
        )
        for col in ["repeat", "fold", "is_train", "group", "n"]:
            r[col] = r[col].astype(int)
        r.insert(0, "task", k)
        mats.append(r)
    inner = pd.concat(mats, ignore_index=True)
    outer = pd.concat([d for _, d, _ in rows], ignore_index=True)
    ref = pd.read_csv(OLD / "outer_targets.csv.gz")
    cols = ["task", "role", "group"]
    test = outer.merge(ref, on=cols, validate="one_to_one")
    assert len(test) == len(ref)
    np.testing.assert_allclose(test.typical_x, test.typical_y, atol=3e-15, rtol=0)
    ref2 = pd.read_csv(OLD / "inner_targets.csv.gz")
    test2 = inner.merge(
        ref2, on=["task", "repeat", "fold", "group"], validate="one_to_one"
    )
    assert len(test2) == len(ref2)
    np.testing.assert_allclose(test2.typical, test2.typical_m, atol=3e-15, rtol=0)
    assert np.array_equal(test2.is_train.eq(1), test2.role.eq("train"))
    assert (
        outer.loc[outer.role == "test", ["mild", "extra_m", "aux_mixed"]]
        .isna()
        .all()
        .all()
    )
    assert inner.loc[inner.is_train.eq(0), ["mild", "aux_mixed"]].isna().all().all()
    csv(outer, OUT / "outer.csv.gz")
    csv(inner, OUT / "inner.csv.gz")
    raw, d, _, _, _ = data()
    fields = [
        "group",
        "typical",
        "delta_m",
        "batch_E",
        "role",
        "mild",
        "extra_m",
        "mild_minus_mean_m",
        "bound_m",
        "limited",
        "aux_mixed",
    ]
    stats = []
    for key in ["fixed", "full"]:
        f = outer[outer.task == key]
        joined = d.merge(f[fields], on="group", validate="one_to_one")
        joined = joined.rename(columns={"split": "historical_split"})
        for role, part in joined.groupby("role"):
            if role == "test":
                part = part.drop(columns=fields[5:])
            csv(part, OUT / "adjusted" / f"{key}_{role}_{len(part)}.csv")
            stats.extend(dispersion(part, key + "_" + role))
        csv(
            raw.merge(
                f[["group", "y", "n", *fields[1:]]], on="group", validate="many_to_one"
            ),
            OUT / "adjusted" / f"{key}_observations_110.csv",
        )
        if key == "fixed":
            from poa_typical.predict import COLUMNS

            sample = joined.loc[joined.role.eq("test"), ["members", *COLUMNS]].rename(
                columns={"members": "sample_id"}
            )
            csv(sample, HERE / "examples" / "fixed_test.csv")
    csv(d[d.n > 1], OUT / "adjusted" / "duplicates.csv")
    csv(pd.DataFrame(stats), OUT / "dispersion.csv")
    write(
        OUT / "audit.json",
        {
            "raw_sha256": HASH,
            "design_sha256": digest(HERE / "方案.md"),
            "choices_sha256": digest(HERE / "定型.md"),
            "groups": len(d),
            "events": len(raw),
            "tasks": len(rows),
            "outer_rows": len(outer),
            "inner_rows": len(inner),
            "checked_old_outer": len(test),
            "checked_old_inner": len(test2),
            "old_outer_max_error": (test.typical_x - test.typical_y).abs().max(),
            "old_inner_max_error": (test2.typical - test2.typical_m).abs().max(),
            "max_total_shift_m": outer.mild_minus_mean_m.abs().max(),
            "max_extra_m": outer.extra_m.abs().max(),
        },
    )
    print(pd.DataFrame(stats).round(5).to_string(index=False))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--workers", type=int, default=6)
    main(cli.parse_args().workers)
