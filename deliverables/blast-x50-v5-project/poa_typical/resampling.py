"""Paired cluster bootstrap with all repeated predictions of one group kept together."""

import os

import numpy as np
import pandas as pd

from src.select_gpu import choose

from .base import csv, write
from .summary import PRED

B = 50000
SEED = 814173
CONTROLS = [
    "v2",
    "mixed",
    "resp_mixed",
    "default",
    "rf",
    "cat",
    "lgb",
    "svr",
    "bp",
    "free",
    "seven",
    "nobd",
    "diverse",
    "paper",
    "means",
    "dual",
    "mean_e",
    "typical_e",
]


def draw(ids, device):
    """One matrix of bootstrap counts is re-used for every paired statistic."""
    import torch

    nb = len(ids)
    rng = np.random.default_rng(SEED + nb)
    counts = rng.multinomial(nb, np.ones(nb) / nb, size=B)
    return torch.as_tensor(counts, dtype=torch.float64, device=device)


def paired(b, info, pick, pairs, matrix, fn):
    import torch

    # Flatten within-site totals before resampling. Sites contribute their natural case counts.
    summed = pd.DataFrame(matrix).groupby(np.asarray(b[pick])).sum().to_numpy(copy=True)
    a = torch.as_tensor(summed, dtype=torch.float64, device=pairs.device)
    draws = pairs @ a
    np.testing.assert_allclose(
        draws[:100].cpu().numpy(),
        pairs[:100].cpu().numpy() @ summed,
        atol=1.0e-9,
        rtol=2.0e-12,
    )
    all_values = fn(torch.cat([a.sum(0, keepdim=True), draws], dim=0))
    rows = []
    for metric, arr in all_values.items():
        # CPU percentiles adhere to NumPy's documented linear interpolation rule.
        vals = arr.cpu().numpy()
        valid = vals[1:][np.isfinite(vals[1:])]
        lo, mid, hi = np.quantile(valid, [0.025, 0.5, 0.975])
        rows.append(
            dict(
                **info,
                cluster=pick,
                groups=len(summed),
                metric=metric,
                observed=vals[0],
                low=lo,
                median=mid,
                high=hi,
                n_valid=len(valid),
            )
        )
    return rows


def point_effect(a):
    import torch

    n, y, yy, se1, se2, ae1, ae2 = a.T
    sst = yy - y.square() / n
    return {
        "rmse": (se1 / n).sqrt() - (se2 / n).sqrt(),
        "mae": (ae1 - ae2) / n,
        "r2": torch.where(sst > 1.0e-12, (se2 - se1) / sst, torch.nan),
    }


def q_effect(a):
    n, l, p, w, c, b = a.T
    return {
        "wis": l / n,
        "picp80": p / n,
        "mpiw80": w / n,
        "crps": c / n,
        "brier": b / n,
    }


def compare(device):
    df = pd.read_csv(PRED / "point_all.csv.gz")
    data = df[(df.suite == "cv") & (df.role == "test")]
    q = pd.read_csv(PRED / "interval_scores.csv.gz", low_memory=False)
    q = q[(q.role == "test") & (q.suite == "cv")]
    cols = ["task", "group"]
    summary = []
    for key in ["group", "source", "e_gpa"]:
        bootstrap = draw(data[key].unique(), device)
        for target in ["typical", "means"]:
            y = data["typical" if target == "typical" else "y"].to_numpy()
            e1 = data.poa.to_numpy() - y
            for k in CONTROLS:
                e2 = data[k].to_numpy() - y
                info = {"scope": "point", "target": target, "first": "poa", "second": k}
                summary += paired(
                    data,
                    info,
                    key,
                    bootstrap,
                    np.column_stack(
                        [np.ones(len(y)), y, y * y, e1 * e1, e2 * e2, abs(e1), abs(e2)]
                    ),
                    point_effect,
                )
        for kind, target, direct in [
            ("rq", "typical", "direct"),
            ("actual", "events", "direct_events"),
            ("events", "events", "direct_events"),
        ]:
            main = q[
                (q.method == kind) & (q.target == target) & (q.variant == "complete")
            ]
            for alt in [
                direct,
                "no_scale",
                "no_augmentation",
                "no_shrink",
                "no_correction",
            ]:
                # Table 6 uses alternative - complete.
                if alt == direct:
                    other = q[
                        (q.method == direct)
                        & (q.target == target)
                        & (q.variant == "complete")
                    ]
                else:
                    other = q[
                        (q.method == kind) & (q.target == target) & (q.variant == alt)
                    ]
                join = cols + (["sample_id"] if target == "events" else [])
                a = other.sort_values(join).reset_index(drop=True)
                b = main.sort_values(join).reset_index(drop=True)
                pd.testing.assert_frame_equal(a[join], b[join])
                np.testing.assert_array_equal(a.ref, b.ref)
                info = {
                    "scope": "interval",
                    "target": target,
                    "first": alt,
                    "second": kind,
                }
                stats = ["wis", "hit80", "width80", "crps", "brier"]
                arr = np.column_stack(
                    [np.ones(len(a)), a[stats].to_numpy() - b[stats].to_numpy()]
                )
                summary += paired(b, info, key, bootstrap, arr, q_effect)
    return pd.DataFrame(summary)


def run():
    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        gpu = choose()
        os.environ["CUDA_VISIBLE_DEVICES"] = "" if gpu is None else str(gpu)
    import torch

    torch.set_num_threads(1)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    df = compare(device)
    csv(df, PRED / "bootstrap.csv")
    meta = {
        "device": device,
        "gpu": os.getenv("CUDA_VISIBLE_DEVICES"),
        "name": torch.cuda.get_device_name() if device == "cuda" else "cpu",
        "trials": B,
        "init_seed": SEED,
        "rows": len(df),
        "max_mib": torch.cuda.max_memory_allocated() / 2**20 if device == "cuda" else 0,
    }
    write(PRED / "bootstrap.json", meta)
    print(meta)
    print(
        df.query("cluster=='source' and target=='typical' and metric in ('wis','rmse')")
        .round(6)
        .to_string(index=False)
    )


if __name__ == "__main__":
    run()
