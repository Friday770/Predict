"""Paired cluster resampling. Retain repeats, fold memberships and all raw replicates."""

import argparse
import os
from time import monotonic

import numpy as np
import pandas as pd

from poa_refine.resampling import DRAWS, SEED, base_arrays, numerics
from poa_typical.base import csv, data, write
from src.select_gpu import choose

from .common import ABLATE, V4
from .score_interval import SCOPE, SCORES
from .score_point import PAPER, view


def compare(values, models, pairs, names, meta):
    rows = []
    for a, b in pairs:
        dif = values[:, models.index(a)] - values[:, models.index(b)]
        for j, metric in enumerate(names):
            d = dif[1:, j]
            d = d[np.isfinite(d)]
            lo, med, hi = np.quantile(d, [0.025, 0.5, 0.975])
            rows.append(
                dict(
                    **meta,
                    method=a,
                    control=b,
                    metric=metric,
                    draws=len(d),
                    delta=dif[0, j],
                    p025=lo,
                    median=med,
                    p975=hi,
                )
            )
    return rows


def point(f, unit, weight, torch, dev, mode, description):
    models = view(mode)
    pairs = [("batch", m) for m in models if m != "batch"]
    if mode != "ablate":
        pairs.extend([("poa", m) for m in PAPER[1:] + list(ABLATE)])
        pairs.extend([("project_" + m, m) for m in PAPER])
    out = []
    event = f.merge(data()[0][["group", "x50_m"]], on="group", validate="many_to_many")
    for frame, target, key in [
        (f, "typical", "typical"),
        (f, "mean", "y"),
        (event, "event", "x50_m"),
    ]:
        s = base_arrays(frame, key, unit, models)
        v = numerics(s, weight, torch, dev)
        e = frame[models].to_numpy() - frame[key].to_numpy()[:, None]
        np.testing.assert_allclose(
            v[0, :, 0], np.sqrt(np.mean(e * e, axis=0)), rtol=0, atol=1e-12
        )
        np.testing.assert_allclose(
            v[0, :, 1], np.mean(np.abs(e), axis=0), rtol=0, atol=1e-12
        )
        np.testing.assert_allclose(
            v[0, :, 2],
            1 - np.mean(e * e, axis=0) / frame[key].to_numpy().var(),
            rtol=0,
            atol=1e-12,
        )
        out += compare(
            v, models, pairs, ["rmse", "mae", "r2"], dict(**description, target=target)
        )
    return out


def interval(f, unit, weight, torch, dev, description):
    out = []
    for target, frame in f.groupby("target"):
        cols = ["wis", "crps", "brier", "hit80", "mpiw80"]
        keys = ["task", "group", "sample_id"]
        check = ["group", "e_gpa", "source", "ref"]
        models = []
        parts = []
        for name, subset in frame.groupby("method"):
            q = subset.sort_values(keys)
            if not models:
                ref = q
            else:
                assert np.array_equal(ref[keys].to_numpy(), q[keys].to_numpy())
                assert np.array_equal(ref[check].to_numpy(), q[check].to_numpy())
            models.append(name)
            parts.append(q[cols].to_numpy())
        ids, units = pd.factorize(ref[unit], sort=True)
        v = np.column_stack([np.ones(len(ref)), *parts])
        sums = np.zeros((len(units), v.shape[1]))
        np.add.at(sums, ids, v)
        raw = weight @ torch.as_tensor(sums, device=dev, dtype=torch.float64)
        np.testing.assert_allclose(
            raw[:12].cpu().numpy(),
            weight[:12].cpu().numpy() @ sums,
            rtol=1e-12,
            atol=1e-10,
        )
        values = (
            (raw[:, 1:] / raw[:, :1]).cpu().numpy().reshape(-1, len(models), len(cols))
        )
        np.testing.assert_allclose(
            values[0], [a.mean(axis=0) for a in parts], rtol=0, atol=1e-12
        )
        values = np.concatenate([values, np.abs(values[:, :, 3:4] - 0.8)], axis=-1)
        pairs = [(m, "batch") for m in models if m != "batch"]
        if "rq" in models:
            pairs.extend([("direct", "rq"), ("direct_cal", "rq")])
        labels = [
            "wis",
            "crps",
            "brier",
            "picp80",
            "mpiw80",
            "absolute_calibration_error80",
        ]
        out += compare(
            values, models, pairs, labels, dict(**description, target=target)
        )
    return out


def run(mode):
    # Paired point deltas: batch - control. Interval deltas use Table 6 convention: alternative - batch.
    start = monotonic()
    card = choose()
    os.environ["CUDA_VISIBLE_DEVICES"] = "" if card is None else str(card)
    import torch

    torch.set_num_threads(1)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print("resampling", mode, dev, card, flush=True)
    prefix = {"priority": "first_", "all": "", "ablate": "partial_"}[mode]
    if mode == "ablate":
        from .common import ALL
        from .score_interval import assemble, enrich

        iq = enrich(
            pd.concat(
                [
                    assemble(k, f, "ablate")[0]
                    for k in ALL
                    for f in ("typical", "event")
                ],
                ignore_index=True,
            )
        )
        p = pd.read_csv(SCORES / "point_ablation_cases.csv.gz")
    else:
        p = pd.read_csv(SCORES / (prefix + "point_cases.csv.gz"))
        iq = pd.read_csv(
            SCORES / (prefix + "interval_cases.csv.gz"), keep_default_na=False
        )
    p = p[p.role.eq("test")]
    iq = iq[iq.role.eq("test")]
    pts = []
    ints = []
    for si, (scope, keys) in enumerate(SCOPE.items()):
        f = p[p.task.isin(keys)]
        z = iq[iq.task.isin(keys)]
        if f.task.nunique() != len(keys):
            continue
        assert z.task.nunique() == len(keys)
        for ui, unit in enumerate(["group", "source", "e_gpa"]):
            n = f[unit].nunique()
            assert n == z[unit].nunique()
            rng = np.random.default_rng(SEED + 100 * si + ui)
            weights = rng.multinomial(n, np.full(n, 1 / n), size=DRAWS)
            w = torch.as_tensor(
                np.vstack([np.ones((1, n)), weights]), device=dev, dtype=torch.float64
            )
            info = {"scope": scope, "unit": unit, "clusters": n}
            pts += point(f, unit, w, torch, dev, mode, info)
            ints += interval(z, unit, w, torch, dev, info)
        print(scope, round(monotonic() - start, 1), flush=True)
    frame = pd.DataFrame(pts)
    hist = pd.read_csv(V4 / "review/paired.csv")
    joined = hist.merge(
        frame,
        on=["scope", "unit", "target", "metric", "method", "control"],
        validate="one_to_one",
    )
    assert len(joined) > 80
    for col in ("delta", "p025", "p975"):
        np.testing.assert_allclose(
            joined[col + "_x"], joined[col + "_y"], atol=1e-11, rtol=0
        )
    csv(frame, SCORES / (prefix + "point_paired.csv"))
    csv(pd.DataFrame(ints), SCORES / (prefix + "interval_paired.csv"))
    write(
        SCORES / (prefix + "resample.json"),
        {
            "device": dev,
            "card": card,
            "name": torch.cuda.get_device_name() if dev == "cuda" else "cpu",
            "seed": SEED,
            "draws": DRAWS,
            "rows_point": len(pts),
            "rows_interval": len(ints),
            "point_overlap": len(joined),
            "seconds": monotonic() - start,
        },
    )
    print("Done", len(pts), len(ints), len(joined))


if __name__ == "__main__":
    pa = argparse.ArgumentParser()
    pa.add_argument("--mode", choices=["priority", "all", "ablate"], default="all")
    run(pa.parse_args().mode)
