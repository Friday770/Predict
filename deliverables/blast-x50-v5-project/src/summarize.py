"""Aggregate held-out predictions, repeated group CV and raw-event scores."""

import numpy as np
import pandas as pd

from common import DATA, RES, load, scores, write_json

EVAL = RES / "evaluation"
OUT = RES / "summary"
KEYS = {"predicted_m": "local", "paper_m": "xgb"}


def metric_table():
    items = []
    detail = []
    raw = pd.read_csv(DATA / "records.csv")
    for name in ["heldout", "nested", "near", "loo", "prefix"]:
        tab = pd.read_csv(EVAL / name / "predictions.csv")
        if name == "heldout":
            tab["repeat"] = 0
            tab["fold"] = "heldout"
        assert not tab.duplicated(["repeat", "group"]).any()
        joined = tab[["group", "repeat", "fold", *KEYS]].merge(
            raw, on="group", how="inner"
        )
        joined["error_m"] = joined.predicted_m - joined.x50_m
        joined["absolute_error_m"] = joined.error_m.abs()
        joined["paper_error_m"] = joined.paper_m - joined.x50_m
        for unit, z in [("condition", tab), ("event", joined)]:
            count = len(z) // z["repeat"].nunique()
            for field, alg in KEYS.items():
                record = {
                    "evaluation": name,
                    "unit": unit,
                    "model": alg,
                    "n": count,
                    "repetitions": z["repeat"].nunique(),
                }
                y, p = z.x50_m.to_numpy(), z[field].to_numpy()
                items.append(
                    {
                        **record,
                        **scores(y, p),
                        "median_absolute_error": np.median(np.abs(y - p)),
                        "absolute_error_p90": np.quantile(np.abs(y - p), 0.9),
                        "within_5cm": np.mean(np.abs(y - p) <= 0.05),
                    }
                )
                for r, sub in z.groupby("repeat"):
                    assert len(sub) == count
                    detail.append(
                        {
                            **record,
                            "repeat": r,
                            **scores(sub.x50_m.to_numpy(), sub[field].to_numpy()),
                        }
                    )
        if name == "nested":
            # Prove the sample-level decomposition, including measurement scatter.
            for col in KEYS:
                left = np.sum((joined.x50_m - joined[col]) ** 2)
                right = np.sum(joined.within_error**2) + np.sum(
                    tab.n * (tab.x50_m - tab[col]) ** 2
                )
                np.testing.assert_allclose(left, right, atol=1.0e-11)
        joined.sort_values(["repeat", "group"]).to_csv(
            EVAL / name / "raw_predictions.csv", index=False
        )
    a = pd.DataFrame(items)
    a.to_csv(OUT / "scores.csv", index=False)
    pd.DataFrame(detail).to_csv(OUT / "scores_by_repeat.csv", index=False)
    print(
        a[["evaluation", "unit", "model", "rmse", "mae", "r2"]]
        .round(5)
        .to_string(index=False)
    )
    return a


def errors():
    a = pd.read_csv(EVAL / "nested" / "predictions.csv")
    b = a.assign(
        sq=a.error_m**2,
        paper_abs=np.abs(a.paper_m - a.x50_m),
        paper_sq=(a.paper_m - a.x50_m) ** 2,
    )
    ranges = []
    bins = pd.cut(
        b.x50_m,
        [0, 0.2, 0.4, 0.7, np.inf],
        labels=["(0,0.20]", "(0.20,0.40]", "(0.40,0.70]", ">0.70"],
    )
    for key, part in b.groupby(bins, observed=True):
        for col, model in KEYS.items():
            err = part[col] - part.x50_m
            ranges.append(
                {
                    "true_x50_m": key,
                    "model": model,
                    "conditions": int(part.group.nunique()),
                    "rmse": np.mean(err**2) ** 0.5,
                    "mae": err.abs().mean(),
                    "bias": err.mean(),
                    "share_sse": (err**2).sum() / ((b[col] - b.x50_m) ** 2).sum(),
                }
            )
    pd.DataFrame(ranges).to_csv(OUT / "by_size.csv", index=False)
    parts = []
    for key, sub in b.groupby("source"):
        for col, model in KEYS.items():
            y = sub.x50_m.to_numpy()
            p = sub[col].to_numpy()
            parts.append(
                {
                    "source": key,
                    "model": model,
                    "conditions": len(sub) // 5,
                    "events": int(sub.n.sum() / 5),
                    "mae": np.mean(np.abs(y - p)),
                    "rmse": np.sqrt(np.mean((y - p) ** 2)),
                    "bias": (p - y).mean(),
                    "share_sse": ((y - p) ** 2).sum() / ((a[col] - a.x50_m) ** 2).sum(),
                }
            )
    pd.DataFrame(parts).to_csv(OUT / "by_prefix.csv", index=False)
    review = (
        b.groupby("group")
        .agg(
            mean_prediction=("predicted_m", "mean"),
            low_prediction=("predicted_m", "min"),
            high_prediction=("predicted_m", "max"),
            oof_mae=("absolute_error_m", "mean"),
            signed_error=("error_m", "mean"),
            squared_error=("sq", "mean"),
            paper_oof_mae=("paper_abs", "mean"),
        )
        .reset_index()
    )
    review["share_sse"] = review.squared_error / review.squared_error.sum()
    d = load(False)
    review.merge(d, on="group").sort_values("oof_mae", ascending=False).to_csv(
        OUT / "conditions_by_error.csv", index=False
    )
    # Paired sensitivity to composition, without refitting or treating repetitions
    # as independent. Each draw reweights a set of whole prefixes, or conditions.
    result = []
    rng = np.random.default_rng(73131)
    for key in ["group", "source"]:
        g = b.groupby(key).agg(
            n=("x50_m", "size"),
            ours=("sq", "sum"),
            reference=("paper_sq", "sum"),
            abs_local=("absolute_error_m", "sum"),
            abs_paper=("paper_abs", "sum"),
        )
        ids = rng.integers(len(g), size=(20000, len(g)))

        def total(c, g=g, ids=ids):
            return g[c].to_numpy()[ids].sum(1)

        t = total("n")
        changes = {
            "RMSE": np.sqrt(total("ours") / t) - np.sqrt(total("reference") / t),
            "MAE": (total("abs_local") - total("abs_paper")) / t,
        }
        for label, val in changes.items():
            result.append(
                {
                    "unit": key,
                    "metric": label,
                    "draws": len(val),
                    "q025": np.quantile(val, 0.025),
                    "median": np.median(val),
                    "q975": np.quantile(val, 0.975),
                    "share_negative": np.mean(val < 0.0),
                }
            )
    pd.DataFrame(result).to_csv(OUT / "paired_sensitivity.csv", index=False)


def stability():
    a = pd.read_csv(EVAL / "resampling" / "folds.csv")
    h = pd.read_csv(EVAL / "heldout" / "predictions.csv")
    assert a.n_eval.eq(20).all() and a.n_train.eq(78).all()
    result = []
    for col, model in KEYS.items():
        for name, value in scores(h.x50_m.to_numpy(), h[col].to_numpy()).items():
            v = a[("paper_" if model == "xgb" else "") + name].to_numpy()
            result.append(
                {
                    "model": model,
                    "metric": name,
                    "fixed": value,
                    "seeds": len(v),
                    "mean": v.mean(),
                    "sd": v.std(ddof=1),
                    "p10": np.quantile(v, 0.1),
                    "median": np.median(v),
                    "p90": np.quantile(v, 0.9),
                    "fraction_below_fixed": np.mean(v < value),
                }
            )
    pd.DataFrame(result).to_csv(OUT / "split_sensitivity.csv", index=False)
    info = {
        "n": len(a),
        "smaller_local_rmse": int((a.rmse < a.paper_rmse).sum()),
        "smaller_local_mae": int((a.mae < a.paper_mae).sum()),
        "heldout_sse_fraction_max": float(
            h.error_m.pow(2).max() / h.error_m.pow(2).sum()
        ),
        "heldout_largest_error": h.loc[h.absolute_error_m.idxmax(), "members"],
    }
    write_json(OUT / "split_counts.json", info)


def leaders():
    d = load(False)
    y = d.x50_m.to_numpy()
    pred = {}
    for sub in ["cpu", "net", "pso"]:
        with np.load(RES / "nested" / sub / "predictions.npz") as z:
            pred.update({k: z[k] for k in z.files})
    main = pd.read_csv(EVAL / "nested" / "predictions.csv")
    for col in [
        "predicted_m",
        "fixed_m",
        "no_prior_m",
        "no_trend_m",
        "freq0_m",
        "freq1_m",
        "median_m",
    ]:
        pred[col] = main[col].to_numpy().reshape(5, len(d))
    np.testing.assert_allclose(
        pred["paper"].ravel(), main.paper_m.to_numpy(), atol=1.0e-7
    )
    comp = []
    for name, p in pred.items():
        assert p.shape == (5, len(d))
        comp.append(
            {
                "name": name,
                **scores(y, p),
                "rmse_sd": np.sqrt(np.mean((p - y) ** 2, axis=1)).std(ddof=1),
            }
        )
    pd.DataFrame(comp).sort_values("rmse").to_csv(
        OUT / "nested_comparison.csv", index=False
    )


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    metric_table()
    errors()
    stability()
    leaders()
