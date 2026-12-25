"""Cross-check historical fold assignments and scores without training or modifying models."""

import gzip
from collections import Counter, defaultdict
from csv import DictReader
from math import isclose, sqrt
from pathlib import Path
from statistics import mean

import numpy as np

root = Path(__file__).resolve().parents[1]
t3 = root / "poa_typical/results/review"
t4 = root / "poa_refine/results/core"
folds = {f"cv_{r:02d}_{f}" for r in range(3) for f in range(5)}


def entries(path):
    path = Path(path)
    with (gzip.open if path.suffix == ".gz" else open)(
        path, "rt", encoding="utf-8-sig"
    ) as f:
        yield from DictReader(f)


def close(a, b):
    assert isclose(float(a), float(b), rel_tol=0, abs_tol=1e-11), (a, b)


def keyed(path):
    result = {}
    for r in entries(path):
        if r["task"] not in folds | {"fixed"}:
            continue
        key = (r["task"], r["group"])
        assert key not in result
        result[key] = r
    return result


def main():
    if not __debug__:
        raise RuntimeError("Run without -O so the audit assertions are enabled.")
    # Matching rows in the parameter log are required for every tuned Table 3 comparison.
    budget = {
        (r["task"], r["method"]): int(r["budget"])
        for r in entries(t3 / "point_parameters.csv")
        if r["task"] in folds | {"fixed"}
    }
    for method in [
        "poa",
        "rf",
        "bp",
        "svr",
        "cat",
        "lgb",
        "seven",
        "nobd",
        "free",
        "diverse",
    ]:
        assert all(budget[task, method] == 240 for task in folds | {"fixed"})
    raw = list(entries(root / "blast.csv"))
    obs = {r["sample_id"]: r for r in raw}
    inputs = ["s_b", "h_b", "b_d", "t_b", "pf", "x_b", "e_gpa"]
    assert len(raw) == len(obs) == 110
    assert len({tuple(float(r[c]) for c in inputs) for r in raw}) == 98
    p3 = keyed(t3 / "point_all.csv.gz")
    p4 = keyed(t4 / "predictions.csv.gz")
    assert set(p3) == set(p4) and len(p3) == 16 * 98
    for key, a in p3.items():
        b = p4[key]
        assert all(a[c] == b[c] for c in ("role", "members", "source"))
        for col in ("y", "typical", "poa", "e_gpa"):
            close(a[col], b[col])
        members = a["members"].split("|")
        assert len({tuple(obs[i][c] for c in inputs) for i in members}) == 1
        close(mean(float(obs[i]["x50_m"]) for i in members), a["y"])
    for task in folds | {"fixed"}:
        rows = [r for (t, g), r in p3.items() if t == task]
        assert len(rows) == 98
        assert Counter(i for r in rows for i in r["members"].split("|")) == Counter(
            obs.keys()
        )
    for repeat in range(3):
        assert Counter(
            g
            for (t, g), r in p3.items()
            if t.startswith(f"cv_{repeat:02d}_") and r["role"] == "test"
        ) == Counter(map(str, range(98)))
    cv = {k: r for k, r in p3.items() if r["role"] == "test" and k[0] in folds}
    fixed = {k: r for k, r in p3.items() if r["role"] == "test" and k[0] == "fixed"}
    assert len(cv) == 294 and len(fixed) == 20
    ev = {
        (t, g, sid): float(obs[sid]["x50_m"])
        for (t, g), r in cv.items()
        for sid in r["members"].split("|")
    }
    assert len(ev) == 330
    print(
        "Aligned splits, labels, raw means and POA predictions:",
        len(p3),
        len(cv),
        len(ev),
    )
    points3 = {
        (r["design"], r["method"]): r
        for r in entries(t3 / "point_metrics.csv")
        if r["role"] == "test" and r["target"] == "typical"
    }
    points4 = {
        (r["scope"], r["method"]): r
        for r in entries(t4.parent / "review" / "metrics.csv")
        if r["role"] == "test" and r["target"] == "typical"
    }
    print("Point model | fixed: RMSE MAE R2 | outer: RMSE MAE R2")
    for name in (
        "poa",
        "default",
        "rf",
        "bp",
        "svr",
        "cat",
        "lgb",
        "seven",
        "nobd",
        "free",
        "diverse",
        "batch",
        "flex",
        "guarded",
        "capmat",
    ):
        fourth = name in ["batch", "flex", "guarded", "capmat"]
        dat = p4 if fourth else p3
        met = points4 if fourth else points3
        vals = []
        for ids, design in [(fixed, "fixed"), (cv, "cv3" if fourth else "cv")]:
            y = np.array([float(cvrec["typical"]) for cvrec in ids.values()])
            pred = np.array([float(dat[k][name]) for k in ids])
            s = (
                sqrt(mean((y - pred) ** 2)),
                mean(abs(y - pred)),
                1 - sum((y - pred) ** 2) / sum((y - y.mean()) ** 2),
            )
            for c, val in zip(("rmse", "mae", "r2"), s):
                close(met[design, name][c], val)
            vals += list(s)
        print(name, *(f"{x:.6f}" for x in vals))

    qa = defaultdict(dict)

    def score(row, method, event, sid=""):
        k = row["task"], row["group"]
        assert row["members"] == cv[k]["members"]
        close(row["typical"], cv[k]["typical"])
        if event:
            k += (sid,)
            y = ev[k]
        else:
            y = float(cv[k]["typical"])
        if "ref" in row:
            close(row["ref"], y)
        assert k not in qa[method]
        qa[method][k] = score_interval(row, y)

    def score_interval(row, y):
        total = 0.5 * abs(y - float(row["q500"]))
        d = {}
        for level in [80, 85, 90, 95]:
            lo = (100 - level) * 5
            lower, u = float(row[f"q{lo:03d}"]), float(row[f"q{1000 - lo:03d}"])
            assert 0 <= lower <= u
            total += lo / 1000 * (u - lower) + max(lower - y, y - u, 0.0)
            d["picp" + str(level)] = int(lower <= y <= u)
            d["mpiw" + str(level)] = u - lower
        d["wis"] = total / 4.5
        return d

    m3 = {
        "rq": "typical",
        "direct": "typical",
        "events": "events",
        "actual": "events",
        "direct_events": "events",
    }
    for r in entries(t3 / "interval_cv.csv.gz"):
        if (
            r["task"] in folds
            and r["role"] == "test"
            and r["variant"] == "complete"
            and m3.get(r["method"]) == r["target"]
        ):
            score(r, r["method"], r["target"] == "events", r["sample_id"])
    for r in entries(t4 / "quantiles.csv.gz"):
        if r["task"] in folds and r["role"] == "test":
            name = r["method"] + "_" + r["target"]
            close(r["mu"], p4[r["task"], r["group"]][r["method"]])
            event = r["target"] == "event"
            for sid in r["members"].split("|") if event else [""]:
                score(r, name, event, sid)
    s3 = {
        r["method"]: r
        for r in entries(t3 / "interval_metrics.csv")
        if r["design"] == "cv"
        and r["role"] == "test"
        and r["variant"] == "complete"
        and m3.get(r["method"]) == r["target"]
    }
    s4 = {
        r["method"] + "_" + r["target"]: r
        for r in entries(t4.parent / "interval_summary.csv")
        if r["scope"] == "cv3"
        and r["role"] == "test"
        and r["target"] != "typical_for_event"
    }
    assert qa.keys() == (s3 | s4).keys()
    print("Interval model | N hits80 PICP80 MPIW80 WIS")
    for method, summary in (s3 | s4).items():
        out = qa[method]
        assert len(out) == int(summary["N"])
        assert out.keys() == (
            ev.keys() if summary["target"] in ["event", "events"] else cv.keys()
        )
        for col in next(iter(out.values())):
            close(mean(v[col] for v in out.values()), summary[col])
        print(
            method,
            len(out),
            sum(v["picp80"] for v in out.values()),
            *(f"{float(summary[c]):.6f}" for c in ["picp80", "mpiw80", "wis"]),
        )
    # Rebuild the 3rd round ablations from the stored quantiles of each fold.
    for name, target in [("rq", "typical"), ("actual", "events")]:
        alternatives = {
            r["variant"]: r
            for r in entries(t3 / "interval_metrics.csv")
            if r["design"] == "cv"
            and r["role"] == "test"
            and r["method"] == name
            and r["target"] == target
        }
        assert set(alternatives) == {
            "complete",
            "no_scale",
            "no_augmentation",
            "no_shrink",
            "no_correction",
        }
        for task in sorted(folds):
            for row in entries(t3.parent / "interval" / name / task / "pred.csv.gz"):
                if row["role"] != "test":
                    continue
                orig = cv[task, row["group"]]
                close(orig["poa"], row["mu"])
                row.update({k: orig[k] for k in ["members", "task", "typical"]})
                for sid in orig["members"].split("|") if target == "events" else [""]:
                    score(row, name + "_" + row["variant"], target == "events", sid)
        for v, s in alternatives.items():
            out = qa[name + "_" + v]
            assert out.keys() == qa[name].keys()
            for col in next(iter(out.values())):
                close(mean(d[col] for d in out.values()), s[col])
            if v == "complete":
                for key, d in out.items():
                    for col, value in d.items():
                        close(value, qa[name][key][col])
            print(
                "ablation",
                name,
                v,
                *(f"{float(s[c]):.6f}" for c in ["picp80", "mpiw80", "wis"]),
            )
    # Fixed training inner predictions were used in selection. Keep these apart from the outer folds.
    print("Inner | N, PICP and MPIW at 80, 85, 90, 95%, then WIS")
    for old, direct, kind in [
        ("rq", "direct", "typical"),
        ("actual", "direct_events", "event"),
    ]:
        keys = None
        for folder in [
            t3.parent / "interval" / old,
            t3.parent / "interval" / direct,
            t4.parent / "interval/batch" / kind,
        ]:
            rows = list(entries(folder / "fixed/inner.csv.gz"))
            assert all(p3["fixed", r["group"]]["role"] == "train" for r in rows)
            current = sorted(
                (r["repeat"], r["fold"], r["group"], float(r["reference"]))
                for r in rows
            )
            assert len(rows) == (234 if kind == "typical" else 267)
            if keys is not None:
                for ref, new in zip(keys, current, strict=True):
                    assert ref[:3] == new[:3]
                    close(ref[3], new[3])
            keys = current
            scores = [score_interval(r, float(r["reference"])) for r in rows]
            m = {c: mean(r[c] for r in scores) for c in scores[0]}
            close(
                m["wis"],
                min(
                    float(trial["WIS"])
                    for trial in entries(folder / "fixed/trials.csv")
                ),
            )
            print(
                "inner",
                folder.name,
                len(rows),
                *(
                    f"{m[c]:.6f}"
                    for c in [
                        "picp80",
                        "mpiw80",
                        "picp85",
                        "mpiw85",
                        "picp90",
                        "mpiw90",
                        "picp95",
                        "mpiw95",
                        "wis",
                    ]
                ),
            )
            for task in sorted(folds | {"fixed"}):
                trials = list(entries(folder / task / "trials.csv"))
                assert len(trials) == 32
                search_fields = [
                    "beta",
                    "jitter",
                    "omega",
                    "max_depth",
                    "iterations",
                    "learning_rate",
                    "minimum",
                    "lambda_l2",
                ]
                assert len({tuple(r[f] for f in search_fields) for r in trials}) == 32
    # Paired sensitivity of WIS on the same prefix clusters as third round.
    ids = sorted({r["source"] for r in cv.values()})
    n = len(ids)
    assert n == 10
    counts = np.random.default_rng(814173 + n).multinomial(
        n, np.ones(n) / n, size=50000
    )
    for x, y in [
        ("direct", "rq"),
        ("direct_events", "actual"),
        ("rq", "batch_typical"),
        ("actual", "batch_event"),
        ("direct", "batch_typical"),
        ("direct_events", "batch_event"),
    ]:
        result = np.zeros((n, 2))
        assert qa[x].keys() == qa[y].keys()
        for k, d in qa[x].items():
            result[ids.index(cv[k[:2]]["source"])] += [1, d["wis"] - qa[y][k]["wis"]]
        weights, delta = (counts @ result).T
        print(
            "WIS (mm)",
            x,
            "-",
            y,
            1000 * result[:, 1].sum() / result[:, 0].sum(),
            np.quantile(1000 * delta / weights, [0.025, 0.975]),
        )
    print("OK")


if __name__ == "__main__":
    main()
