"""Check the selected variant's point and interval metrics from saved predictions. Only NumPy and pandas are required."""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DIR = ROOT / "results" / "scores"
LEVELS = [80, 85, 90, 95]
CV = [f"cv_{i:02}_{k}" for i in range(20) for k in range(5)]
FRESH = [f"fresh_{i:02}_{k}" for i in range(20) for k in range(5)]
PARTS = [
    ("fixed", "train", ["fixed"]),
    ("fixed", "test", ["fixed"]),
    ("cv3", "test", CV[:15]),
    ("cv20", "test", CV),
    ("fresh20", "test", FRESH),
    ("all40", "test", CV + FRESH),
]


def get(name):
    return pd.read_csv(DIR / name, keep_default_na=False)


def same(a, b):
    np.testing.assert_allclose(
        np.asarray(a, dtype=float), np.asarray(b, dtype=float), atol=2e-11, rtol=0
    )


def observations():
    sample = get("observations.csv")
    x = ["s_b", "h_b", "b_d", "t_b", "pf", "x_b", "e_gpa"]
    assert len(sample) == 110 and sample.sample_id.is_unique
    raw = pd.read_csv(ROOT.parent / "blast.csv")
    pd.testing.assert_frame_equal(sample[raw.columns], raw)
    assert sample.groupby("group").size().gt(1).sum() == 8
    assert len(sample.drop_duplicates(x)) == sample.group.nunique() == 98
    assert sample.groupby(x).group.nunique().eq(1).all()
    assert sample.groupby("group")[x].nunique().eq(1).all().all()
    same(sample.y, sample.groupby("group").x50_m.transform("mean"))
    assert sample.groupby("group").x50_m.nunique().gt(1).sum() == 7
    return sample[["sample_id", "group", "x50_m", "y"]]


def stats(y, fit):
    error = fit - np.reshape(np.asarray(y), (-1, 1))
    return np.column_stack(
        [
            np.sqrt((error**2).mean(axis=0)),
            np.abs(error).mean(axis=0),
            1 - np.sum(error**2, axis=0) / np.sum((y - np.mean(y)) ** 2),
        ]
    )


def points(obs):
    table = get("point_metrics.csv")
    pred = get("point_cases.csv.gz")
    assert len(pred) == 4018 and not pred.duplicated(["task", "group"]).any()
    assert set(pred.task) == set(CV + FRESH + ["fixed"])
    assert len(pred[pred.task == "fixed"]) == 98
    assert pred[pred.task != "fixed"].role.eq("test").all()
    for keys in (CV, FRESH):
        for i in range(20):
            z = pred[pred.task.isin(keys[5 * i : 5 * (i + 1)])]
            np.testing.assert_array_equal(np.sort(z.group), np.arange(98))
    y0 = obs.drop_duplicates("group").set_index("group").y
    same(pred.y, y0.loc[pred.group])
    rows = 0
    methods = table.method.unique().tolist()
    assert len(methods) == 49 and {"poa_diverse", "original_batch"}.issubset(methods)
    for scope, role, keys in PARTS:
        d = pred[pred.role.eq(role) & pred.task.isin(keys)]
        e = d.merge(obs[["sample_id", "group", "x50_m"]], on="group")
        for target, a, field in [
            ("typical", d, "typical"),
            ("mean", d, "y"),
            ("event", e, "x50_m"),
        ]:
            selected = table[
                table.scope.eq(scope) & table.role.eq(role) & table.target.eq(target)
            ]
            assert selected.method.is_unique
            check = selected.set_index("method").loc[methods]
            assert check.N.eq(len(a)).all()
            same(
                check[["rmse", "mae", "r2"]],
                stats(a[field].to_numpy(), a[methods].to_numpy()),
            )
            rows += len(check)
    assert len(table) == rows == 882
    print("Verified point rows", rows)
    return pred


def continuous_score(y, q, t):
    # Direct integrals of F^2 below y and (1-F)^2 above y. This checks the
    # survival-function identity used by the training code via a different formula.
    p = t[0]
    a = np.maximum((q[:, 1] - q[:, 0]) / np.log(t[1] / t[0]), 1e-4)
    b = np.maximum((q[:, -1] - q[:, -2]) / np.log(t[1] / t[0]), 1e-4)
    s = q[:, 0]
    e = q[:, -1]
    u = np.minimum(0, y - s)
    v = np.maximum(0, y - e)
    result = (
        0.5 * p**2 * a * (-np.expm1(-2 * s / a))
        - u
        + 2 * p * a * np.expm1(u / a)
        + 0.5 * p**2 * b
        + v
        + 2 * p * b * np.expm1(-v / b)
    )
    for j in range(len(t) - 1):
        left = q[:, j]
        right = q[:, j + 1]
        midpoint = np.clip(y, left, right)
        ratio = np.divide(
            midpoint - left, right - left, out=np.zeros_like(y), where=right > left
        )
        f = t[j] + (t[j + 1] - t[j]) * ratio

        def area(h, i, k):
            return h * (i**2 + i * k + k**2) / 3

        result += area(midpoint - left, t[j], f) + area(
            right - midpoint, 1 - f, 1 - t[j + 1]
        )
    return result


def intervals(pred, obs):
    tab = get("interval_metrics.csv")
    q = get("interval_quantiles.csv.gz")
    cases = get("interval_cases.csv.gz")
    x = ["task", "role", "group", "method", "target"]
    assert not q.duplicated(x).any() and len(q) == 4018 * 18
    a = cases.merge(q, on=x, validate="many_to_one")
    assert len(a) == len(cases) == (4018 + 4510) * 9
    key = ["task", "role", "group"]
    ref = pred.set_index(key).typical
    ty = a[a.target == "typical"]
    same(ty.ref, ref.loc[pd.MultiIndex.from_frame(ty[key])])
    ev = a[a.target == "event"]
    same(ev.ref, obs.set_index("sample_id").x50_m.loc[ev.sample_id])
    np.testing.assert_array_equal(
        ev.group, obs.set_index("sample_id").group.loc[ev.sample_id]
    )
    assert not a.duplicated(x + ["sample_id"]).any()
    names = sorted(k for k in q if k.startswith("q") and k[1:].isdigit())
    tau = np.array([int(k[1:]) / 1000 for k in names])
    vals = a[names].to_numpy()
    assert (
        len(tau) == 19
        and np.isfinite(vals).all()
        and (vals >= 0).all()
        and (np.diff(vals, axis=1) >= 0).all()
    )
    y = a.ref.to_numpy()
    same(a.crps, continuous_score(y, vals, tau))
    # Independent evaluation from quantile (pinball) losses.
    wis = 0.5 * abs(y - a.q500)
    for level in LEVELS:
        target = (100 - level) * 5
        lo = a[f"q{target:03}"].to_numpy()
        hi = a[f"q{1000 - target:03}"].to_numpy()
        ql = target / 1000
        wis += np.maximum(ql * (y - lo), (ql - 1) * (y - lo)) + np.maximum(
            (1 - ql) * (y - hi), -ql * (y - hi)
        )
        same(a[f"hit{level}"], (y >= lo) & (y <= hi))
        same(a[f"mpiw{level}"], hi - lo)
    same(a.wis, wis / 4.5)
    # Right-continuous CDF at 0.20 m, with exponential lower/upper tails.
    c = np.full(len(a), np.nan)
    below = vals[:, 0] > 0.2
    above = vals[:, -1] <= 0.2
    ratio = np.log(tau[1] / tau[0])
    c[below] = tau[0] * np.exp(
        (0.2 - vals[below, 0])
        / np.maximum((vals[below, 1] - vals[below, 0]) / ratio, 0.0001)
    )
    c[above] = 1 - tau[0] * np.exp(
        (vals[above, -1] - 0.2)
        / np.maximum((vals[above, -1] - vals[above, -2]) / ratio, 0.0001)
    )
    for j in range(18):
        ix = (vals[:, j] <= 0.2) & (vals[:, j + 1] > 0.2)
        c[ix] = tau[j] + (0.2 - vals[ix, j]) / (vals[ix, j + 1] - vals[ix, j]) * (
            tau[j + 1] - tau[j]
        )
    same(a.prob, 1 - c)
    same(a.brier, ((y > 0.2) - (1 - c)) ** 2)
    rows = 0
    for scope, role, keys in PARTS:
        u = a[a.role.eq(role) & a.task.isin(keys)]
        selected = tab[tab.scope.eq(scope) & tab.role.eq(role)].set_index(
            ["target", "method"]
        )
        assert selected.index.is_unique
        for pair, d in u.groupby(["target", "method"]):
            r = selected.loc[pair]
            assert int(r.N) == len(d)
            for n in LEVELS:
                same(r[f"hits{n}"], d[f"hit{n}"].sum())
                same(r[f"picp{n}"], d[f"hit{n}"].mean())
                same(r[f"mpiw{n}"], d[f"mpiw{n}"].mean())
            for f in ["wis", "crps", "prob", "brier"]:
                same(r[f], d[f].mean())
            rows += 1
    assert rows == len(tab) == 108
    print("Verified interval rows", rows, "and", len(a), "case-level scores")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    obs = observations()
    p = points(obs)
    intervals(p, obs)
