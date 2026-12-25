"""Compare identical folds, derive training-only support flags and report all rows."""

import numpy as np
import pandas as pd

from retrain.base import RESULTS, arr, csv, plans, read, scores, write
from retrain.domain import DEFAULT_RISK, flags, risk_data
from retrain.power import ANCHOR, weights

DEST = RESULTS / "review"
DRAWS = 10000
SEED = 63719
NAMES = [
    "old_xgb",
    "bounded_xgb",
    "old_material",
    "bounded_material",
    "point",
    "lite",
    "point_pso",
    "bounded_pso",
    "graph3_pso",
    "graph9_pso",
]


def collect():
    raw, d = read()
    x, y, _, _ = arr(d)
    f = pd.read_csv(RESULTS / "test_references.csv.gz")
    with np.load(RESULTS / "fixed" / "predictions.npz") as z:
        for alias, k, m in [
            ("old_xgb", "observed", "xgb"),
            ("bounded_xgb", "bounded", "xgb"),
            ("old_material", "observed", "material"),
            ("bounded_material", "bounded", "material"),
        ]:
            f[alias] = z["pred"][
                :, z["train_versions"].tolist().index(k), z["methods"].tolist().index(m)
            ]
    for folder, cols in [
        ("factors", {"centre": "point", "lite": "lite", "strong": "point_pso"}),
        (
            "swarm",
            {
                "regular_bounded": "bounded_pso",
                "regular_graph3": "graph3_pso",
                "regular_graph9": "graph9_pso",
            },
        ),
    ]:
        tab = pd.read_csv(RESULTS / folder / "predictions.csv.gz")
        pd.testing.assert_frame_equal(
            tab[["group", "split", "observed"]], f[["group", "split", "observed"]]
        )
        for orig, dest in cols.items():
            f[dest] = tab[orig]
    risk = []
    portions = []
    for i, (key, r, j, t, v) in enumerate(plans(d)):
        with np.load(RESULTS / "factors" / f"{i:03}.npz") as pack:
            assert np.array_equal(pack["train"], t) and np.array_equal(pack["test"], v)
            baseline = pack["inner"] @ weights(ANCHOR)
            info = risk_data(x[t], y[t], baseline)
            for e, num, value in info:
                risk.append(
                    {
                        "split": i,
                        "suite": key,
                        "e_gpa": e,
                        "support": int(num),
                        "inner_rmse_m": value,
                    }
                )
            if len(v):
                count, level, ok = flags(info, x[v])
                portions.append(
                    pd.DataFrame(
                        {"same_e_n": count, "risk_m": level, "within_support": ok}
                    )
                )
    z = pd.concat([f, pd.concat(portions, ignore_index=True)], axis=1)
    return raw, d, z, pd.DataFrame(risk)


def grouped_bootstrap(a, b, f):
    # One row per condition. Never resample individual repeated predictions.
    err_a = f[a] - f.observed
    err_b = f[b] - f.observed
    group = (
        pd.DataFrame(
            {
                "group": f.group,
                "truth": f.observed,
                "ma": abs(err_a),
                "mb": abs(err_b),
                "sa": err_a**2,
                "sb": err_b**2,
            }
        )
        .groupby("group")
        .mean()
    )
    samples = np.random.default_rng(SEED).integers(
        0, len(group), size=(DRAWS, len(group))
    )
    truth, ma, mb, sa, sb = group.to_numpy().T
    v = truth[samples].var(1)
    u1 = sa[samples].mean(1)
    u2 = sb[samples].mean(1)
    delta = {
        "rmse": np.sqrt(u2) - np.sqrt(u1),
        "mae": (mb - ma)[samples].mean(1),
        "r2": (u1 - u2) / v,
    }
    base = scores(f.observed, f[a])
    new = scores(f.observed, f[b])
    out = []
    for k, samples_delta in delta.items():
        lo, hi = np.quantile(samples_delta, [0.025, 0.975])
        out.append(
            {
                "old": a,
                "new": b,
                "metric": k,
                "old_score": base[k],
                "new_score": new[k],
                "delta": new[k] - base[k],
                "p025": lo,
                "p975": hi,
                "better_fraction": (
                    samples_delta > 0 if k == "r2" else samples_delta < 0
                ).mean(),
                "n_groups": len(group),
                "draws": DRAWS,
            }
        )
    return out


def main():
    DEST.mkdir(exist_ok=True, parents=True)
    raw, d, z, risk = collect()
    csv(risk, DEST / "support_by_fold.csv")
    csv(z, DEST / "predictions.csv.gz")
    rounds = []
    scopes = []
    range_log = []
    pair = []
    feature_risk = []
    for suite, f in z.groupby("suite"):
        event = f.merge(raw[["group", "sample_id", "x50_m"]], on="group")
        for name in NAMES:
            for unit, y, true in [
                ("observed", f, "observed"),
                ("event", event, "x50_m"),
                ("bounded", f, "bounded"),
                ("graph3", f, "graph3"),
                ("graph9", f, "graph9"),
            ]:
                scopes.append(
                    dict(
                        suite=suite,
                        reference=unit,
                        model=name,
                        n=len(y),
                        groups=y.group.nunique(),
                        **scores(y[true], y[name]),
                    )
                )
            for r, h in f.groupby("repeat"):
                rounds.append(
                    dict(
                        suite=suite,
                        repeat=r,
                        model=name,
                        n=len(h),
                        **scores(h.observed, h[name]),
                    )
                )
            for desc, mask in [
                ("above_70cm", f.observed > 0.70),
                ("through_70cm", f.observed <= 0.70),
                ("below_20cm", f.observed < 0.20),
                ("20_to_50cm", (f.observed >= 0.2) & (f.observed <= 0.5)),
                ("above_50cm", f.observed > 0.50),
            ]:
                if mask.any():
                    h = f[mask]
                    range_log.append(
                        dict(
                            suite=suite,
                            model=name,
                            range=desc,
                            conditions=h.group.nunique(),
                            predictions=len(h),
                            mean_actual=h.observed.mean(),
                            mean_pred=h[name].mean(),
                            **scores(h.observed, h[name]),
                        )
                    )
            if name in ["point", "lite", "bounded_xgb"]:
                for limit in [0.05, DEFAULT_RISK, 0.10]:
                    ok = (f.risk_m <= limit) & (f.same_e_n >= 3)
                    for mark, mask in [("supported", ok), ("caution", ~ok)]:
                        if mask.any():
                            g = f[mask]
                            vals = scores(g.observed, g[name])
                            feature_risk.append(
                                dict(
                                    suite=suite,
                                    model=name,
                                    threshold_m=limit,
                                    status=mark,
                                    n=len(g),
                                    total=len(f),
                                    fraction=len(g) / len(f),
                                    conditions=g.group.nunique(),
                                    above_70cm=int((g.observed > 0.70).sum()),
                                    **vals,
                                )
                            )
        if suite in ["five", "ten", "near", "replay"]:
            for a, b in [
                ("old_xgb", "bounded_xgb"),
                ("old_material", "point"),
                ("old_material", "lite"),
                ("old_material", "point_pso"),
                ("old_xgb", "point"),
            ]:
                for rec in grouped_bootstrap(a, b, f):
                    pair.append({"suite": suite, **rec})
    csv(pd.DataFrame(scopes), DEST / "metrics.csv")
    csv(pd.DataFrame(range_log), DEST / "segments.csv")
    csv(pd.DataFrame(rounds), DEST / "per_repeat.csv")
    csv(pd.DataFrame(pair), DEST / "paired.csv")
    csv(pd.DataFrame(feature_risk), DEST / "support.csv")
    warnings = []
    for key in ["five", "ten"]:
        a = z[z.suite == key]
        for group, h in a.groupby("group"):
            for m in [
                "old_xgb",
                "bounded_xgb",
                "old_material",
                "point",
                "lite",
                "point_pso",
            ]:
                err = h[m] - h.observed
                warnings.append(
                    {
                        "suite": key,
                        "group": group,
                        "members": h.members.iloc[0],
                        "e_gpa": h.e_gpa.iloc[0],
                        "model": m,
                        "observed": h.observed.iloc[0],
                        "avg_prediction": h[m].mean(),
                        "min_prediction": h[m].min(),
                        "max_prediction": h[m].max(),
                        "condition_rmse_m": np.sqrt((err**2).mean()),
                        "condition_mae_m": abs(err).mean(),
                        "bias_m": err.mean(),
                        "sse_fraction": (err**2).sum()
                        / ((a[m] - a.observed) ** 2).sum(),
                        "risk_alerts": (~h.within_support).sum(),
                    }
                )
    diag = pd.DataFrame(warnings).sort_values(
        ["suite", "model", "sse_fraction"], ascending=[True, True, False]
    )
    csv(diag, DEST / "by_condition.csv")
    data = z[z.suite == "replay"].copy()
    old = pd.read_csv(RESULTS / "replay" / "replay_20.csv")
    np.testing.assert_array_equal(data.group, old.group)
    for key in ["old_xgb", "bounded_xgb", "old_material", "bounded_material"]:
        np.testing.assert_allclose(
            data[key], old[key.replace("old_", "observed_")], atol=1e-12, rtol=0
        )
    for key in [
        "point",
        "lite",
        "point_pso",
        "bounded_pso",
        "graph3_pso",
        "graph9_pso",
        "same_e_n",
        "risk_m",
        "within_support",
    ]:
        old[key] = data[key].to_numpy()
    csv(old, DEST / "replay_20.csv")
    write(
        DEST / "audit.json",
        {
            "draws": DRAWS,
            "seed": SEED,
            "threshold_m": DEFAULT_RISK,
            "n": len(z),
            "conditions": len(d),
            "events": len(raw),
            "top3_point_sse_share": diag.query("suite=='five' and model=='point'")
            .sse_fraction.iloc[:3]
            .sum(),
        },
    )
    print(
        pd.DataFrame(pair)
        .query("suite=='five' and new in ['point','bounded_xgb']")
        .round(6)
        .to_string(index=False)
    )
    print(
        pd.DataFrame(feature_risk)
        .query("suite in ['five','ten'] and model=='point'")
        .round(5)
        .to_string(index=False)
    )
    print(
        pd.DataFrame(range_log)
        .query(
            "suite=='five' and model in ['point','bounded_xgb'] and range=='above_70cm'"
        )
        .round(6)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
