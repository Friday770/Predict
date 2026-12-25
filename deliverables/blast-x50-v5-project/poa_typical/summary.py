"""Tidy outer scores. Display duplicated observations only when evaluating single events."""

import argparse

import numpy as np
import pandas as pd

from .base import OUT, VARS, config, csv, data, group, index, inner, metrics, sample
from .baselines import FROZEN
from .distribution import HI, LEVELS, LO, QCOLS, cdf, crps, scale, wis
from .interval import KINDS
from .interval import ROOT as RQROOT
from .interval import block as interval_block
from .point import TESTED, where

PRED = OUT / "review"
PRED.mkdir(exist_ok=True, parents=True)
SMALL = tuple([k for k in index() if group(k) in ("fixed", "cv", "full")])
BENCH = tuple(k for k in SMALL if k != "full")
PROXY = tuple(k for k in index() if group(k) in ("source", "elastic"))
LARGE = tuple(index())
POINTS = [
    "poa",
    "mixed",
    "v2",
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
    "events",
    "means",
    "dual",
    "resp_poa",
    "resp_mixed",
    "mean_e",
    "typical_e",
    "default_prior",
    "paper",
    "paper_raw",
    *FROZEN,
]
DISTS = [
    "rq",
    "actual",
    "direct",
    "events",
    "direct_events",
    "mixed",
    "mixed_actual",
    "resp",
    "resp_actual",
    "means",
]
NAMES = {
    "near": "相近工况五折",
    "fixed": "固定划分",
    "cv": "三次分组五折",
    "five20": "20 次分组五折",
    "balanced": "20 次均衡三折",
    "source": "按编号前缀留出",
    "elastic": "按 E 留出",
    "full": "全量拟合",
    "inner": "固定训练集内层三次五折",
}


def tasks(kind, interval=False):
    if (
        kind in ("poa", "mixed")
        and not interval
        or (interval and kind in ("rq", "actual"))
    ):
        return LARGE
    if interval and kind in ("mixed", "mixed_actual"):
        return SMALL + PROXY
    if not interval and kind in ("rf", "bp", "cat", "svr", "lgb"):
        return BENCH
    return SMALL


def designs(df):
    for key in (
        "fixed",
        "cv",
        "five20",
        "balanced",
        "near",
        "source",
        "elastic",
        "full",
    ):
        names = ["cv", "cv_more"] if key == "five20" else [key]
        tmp = df[df.suite.isin(names)]
        if key == "five20" and len(tmp.task.unique()) != 100:
            continue
        if len(tmp):
            yield key, tmp


def meta():
    f = pd.read_csv(OUT / "outer_targets.csv.gz")
    f["suite"] = f.task.map(group)
    f["repeat"] = f.task.map(lambda s: int(s.split("_")[1]) if s.count("_") == 2 else 0)
    f["fold"] = f.task.map(lambda s: int(s.split("_")[-1]) if "_" in s else 0)
    return f


def load_point(quick=False):
    f = meta().merge(
        pd.read_csv(OUT / "controls.csv.gz"),
        on=["task", "role", "group"],
        validate="one_to_one",
    )
    records = []
    for k in [*TESTED, "resp_poa", "resp_mixed", "rf", "bp", "svr", "cat", "lgb"]:
        outputs = []
        for key in tasks(k):
            folder = where(key, k)
            if quick and not (folder / "best.json").exists():
                continue
            cfg = config(folder / "best.json")
            a = pd.read_csv(folder / "pred.csv")[["group", "role", "prediction"]]
            outputs.append(a.rename(columns={"prediction": k}).assign(task=key))
            records.append(
                {
                    a: b
                    for a, b in cfg.items()
                    if a not in ("inner_group_ids", "params", "training_seconds")
                }
                | {"params": str(cfg["params"])}
            )
        if outputs:
            f = f.merge(
                pd.concat(outputs, ignore_index=True),
                how="left",
                on=["task", "group", "role"],
                validate="one_to_one",
            )
        else:
            f[k] = np.nan
    f["dual"] = 0.7 * f.poa + 0.3 * f.means
    f["mixture_label"] = 0.7 * f.typical + 0.3 * f.y
    csv(pd.DataFrame(records), PRED / "point_parameters.csv")
    csv(f, PRED / "point_all.csv.gz")
    csv(f[f.task == "fixed"], PRED / "point_fixed.csv")
    return f


def refs(a):
    raw = data()[0]
    yield "typical", a, "typical"
    yield "means", a, "y"
    yield (
        "events",
        a.merge(raw[["group", "sample_id", "x50_m"]], on="group", how="left"),
        "x50_m",
    )


def summarize_point(f):
    all_rows = []
    by_rep = []
    by_fold = []
    for design, sub in designs(f):
        for role, h in sub.groupby("role"):
            for label, block, key in refs(h):
                for model in POINTS:
                    if block[model].isna().any():
                        continue
                    info = {
                        "design": design,
                        "role": role,
                        "target": label,
                        "method": model,
                    }
                    all_rows.append(dict(**info, **metrics(block[key], block[model])))
                    if role == "test":
                        for r, a in block.groupby("repeat"):
                            by_rep.append(
                                dict(**info, repeat=r, **metrics(a[key], a[model]))
                            )
                        if design != "five20":
                            for task, a in block.groupby("task"):
                                tag = (
                                    "E=" + str(a.e_gpa.iloc[0])
                                    if design == "elastic"
                                    else a.source.iloc[0]
                                    if design == "source"
                                    else ""
                                )
                                by_fold.append(
                                    dict(
                                        **info,
                                        task=task,
                                        held=tag,
                                        **metrics(a[key], a[model]),
                                    )
                                )
    for k in [*TESTED, "resp_poa", "resp_mixed", "rf", "bp", "svr", "cat", "lgb"]:
        path = where("fixed", k) / "inner.csv"
        if not path.exists():
            continue
        z = pd.read_csv(path)
        target = k if k in ("events", "means") else "typical"
        all_rows.append(
            dict(
                design="inner",
                role="validation",
                target=target,
                method=k,
                **metrics(z.reference, z.prediction),
            )
        )
    # Actual regression target of the optional mixed training branch.
    for design in ["fixed", "full"]:
        block = f[(f.task == design) & (f.role == "train")]
        for k in ("mixed", "resp_mixed"):
            all_rows.append(
                dict(
                    design=design,
                    role="train",
                    target="mixed_label",
                    method=k,
                    **metrics(block.mixture_label, block[k]),
                )
            )
    tab = pd.DataFrame(all_rows)
    csv(tab, PRED / "point_metrics.csv")
    csv(pd.DataFrame(by_fold), PRED / "point_folds.csv")
    csv(pd.DataFrame(by_rep), PRED / "point_repeats.csv")
    print(
        tab.query(
            "target=='typical' and role=='test' and method in ('poa','mixed','v2','resp_mixed')"
        )
        .round(5)
        .to_string(index=False)
    )
    sub = f[(f.role == "test") & (f.suite == "cv")]
    rows = []
    for k, h in sub.groupby("group"):
        row = {
            "group": k,
            "members": h.members.iloc[0],
            "E": h.e_gpa.iloc[0],
            "observed": h.y.iloc[0],
            "low_ref": h.typical.min(),
            "high_ref": h.typical.max(),
            "typical_range": h.typical.max() - h.typical.min(),
            "mae": (h.poa - h.typical).abs().mean(),
            "mae_means": (h.poa - h.y).abs().mean(),
        }
        for r, v in h.groupby("repeat"):
            row.update(
                {
                    f"target{r + 1}": v.typical.iloc[0],
                    f"prediction{r + 1}": v.poa.iloc[0],
                }
            )
        rows.append(row)
    csv(pd.DataFrame(rows).sort_values("mae", ascending=False), PRED / "cases_cv.csv")
    desc = []
    for des, h in designs(f[f.role == "test"]):
        for cnt, z in h.groupby(np.minimum(h.batch_E, 3)):
            desc.append(
                dict(
                    design=des,
                    batch=int(cnt),
                    mean_abs_shift=np.mean(abs(z.typical - z.y)),
                    **metrics(z.typical, z.poa),
                )
            )
    csv(pd.DataFrame(desc), PRED / "batch_size.csv")


def qmetrics(b):
    rec = {
        "N": len(b),
        "wis": b.wis.mean(),
        "crps": b.crps.mean(),
        "brier": b.brier.mean(),
        "base": b.brier_base.mean(),
        "actual_freq": b.event.mean(),
        "pred_prob": b.prob.mean(),
    }
    for l in LEVELS:
        rec["picp" + str(l)] = b["hit" + str(l)].mean()
        rec["mpiw" + str(l)] = b["width" + str(l)].mean()
    return rec


def score_q(h):
    q = h[QCOLS].to_numpy()
    y = h["ref"].to_numpy()
    h = h.copy()
    h["prob"] = 1.0 - cdf(0.20, q)
    h["event"] = (y > 0.20).astype(int)
    h["brier"] = (h.prob - h.event) ** 2
    h["brier_base"] = (h.base - h.event) ** 2
    h["wis"] = wis(y, q)
    h["crps"] = crps(y, q)
    for l, j, k in zip(LEVELS, LO, HI):
        h[f"hit{l}"] = ((y >= q[:, j]) & (y <= q[:, k])).astype(int)
        h[f"width{l}"] = q[:, k] - q[:, j]
    return h


def qframes(quick=False):
    table = meta()
    raw = data()[0]
    summaries = []
    scored = []
    for kind in DISTS:
        chunks = []
        for task in tasks(kind, True):
            if quick and group(task) in ("cv_more", "balanced"):
                continue
            root = RQROOT / kind / task
            if quick and not (root / "best.json").exists():
                continue
            cfg = config(root / "best.json")
            summaries.append(
                dict(
                    task=task,
                    method=kind,
                    inner_wis=cfg["inner_wis"],
                    winner=cfg["winner"],
                    train_N=cfg["train_N"],
                    augmented=cfg["train_aug_N"],
                    **cfg["parameters"],
                )
            )
            f = pd.read_csv(root / "pred.csv.gz")
            if task not in ("fixed", "full"):
                f = f[f.role == "test"]
            chunks.append(f.assign(task=task))
        if not chunks:
            continue
        b = pd.concat(chunks, ignore_index=True).merge(
            table, on=["task", "group", "role"], validate="many_to_one"
        )
        b["method"] = kind
        _first, second, _direct = KINDS[kind]
        target = "typical" if second == "poa" else second
        # The same interval is also scored on the wrong target as a diagnostic.
        labels = [target] + (
            ["events", "means"] if kind in ["rq", "mixed", "resp"] else []
        )
        for label in labels:
            a = b if label == target else b[b.variant == "complete"]
            if label == "events":
                a = a.merge(raw[["group", "sample_id", "x50_m"]], on="group")
                base = raw.assign(excess=raw.x50_m > 0.20)
                rates = {
                    key: base.loc[base.group.isin(index()[key][0]), "excess"].mean()
                    for key in a.task.unique()
                }
                ref = a.x50_m
            else:
                col = "y" if label == "means" else "typical"
                rates = (
                    table[table.role == "train"]
                    .assign(excess=table.loc[table.role == "train", col] > 0.20)
                    .groupby("task")
                    .excess.mean()
                )
                ref = a[col]
            scored.append(
                score_q(a.assign(target=label, ref=ref, base=a.task.map(rates)))
            )
        f = pd.read_csv(RQROOT / kind / "fixed" / "inner.csv.gz")
        rates = {}
        for r, k, t, v in inner(index()["fixed"][0]):
            rates[(r, k)] = (sample(t, second)[1] > 0.20).mean()
        base = [rates[(r, k)] for r, k in zip(f["repeat"], f["fold"])]
        scored.append(
            score_q(
                f.assign(
                    method=kind,
                    target=target,
                    suite="inner",
                    role="validation",
                    variant="complete",
                    ref=f.reference,
                    base=base,
                    task="inner",
                )
            )
        )
    y = pd.concat(scored, ignore_index=True)
    csv(pd.DataFrame(summaries), PRED / "interval_parameters.csv")
    # Component predictions remain in the individual fold archives. Store all scoring terms.
    csv(y.drop(columns=QCOLS), PRED / "interval_scores.csv.gz")
    csv(
        y[(y.suite == "fixed") & (y.variant == "complete")], PRED / "interval_fixed.csv"
    )
    csv(y[(y.suite == "cv") & (y.variant == "complete")], PRED / "interval_cv.csv.gz")
    return y


def summarize_q(y):
    results = []
    reliability = []
    size = []
    folds = []
    for name, a in [*designs(y), ("inner", y[y.suite == "inner"])]:
        for (kind, variant, label, role), q in a.groupby(
            ["method", "variant", "target", "role"]
        ):
            if name == "five20" and q.task.nunique() != 100:
                continue
            if name == "balanced" and q.task.nunique() != 60:
                continue
            info = {
                "design": name,
                "role": role,
                "method": kind,
                "target": label,
                "variant": variant,
            }
            results.append(dict(**info, **qmetrics(q)))
            if variant != "complete":
                continue
            if role == "test" and name != "five20":
                for key, g in q.groupby("task"):
                    tag = (
                        "E=" + str(g.e_gpa.iloc[0])
                        if name == "elastic"
                        else g.source.iloc[0]
                        if name == "source"
                        else ""
                    )
                    folds.append(dict(**info, task=key, held=tag, **qmetrics(g)))
            for j in range(5):
                z = q[np.minimum(np.floor(q.prob * 5).astype(int), 4) == j]
                reliability.append(
                    dict(
                        **info,
                        lower=j / 5,
                        upper=(j + 1) / 5,
                        N=len(z),
                        predicted=z.prob.mean(),
                        observed=z.event.mean(),
                    )
                )
            if not q.mu.isna().all():
                for key, g in q.groupby(
                    pd.cut(
                        q.mu,
                        [-np.inf, 0.2, 0.45, np.inf],
                        labels=["small", "middle", "large"],
                    ),
                    observed=True,
                ):
                    size.append(
                        dict(
                            **info,
                            band=key,
                            rmse=np.sqrt(((g.ref - g.mu) ** 2).mean()),
                            **qmetrics(g),
                        )
                    )
    tab = pd.DataFrame(results)
    csv(tab, PRED / "interval_metrics.csv")
    csv(pd.DataFrame(folds), PRED / "interval_folds.csv")
    csv(pd.DataFrame(reliability), PRED / "reliability.csv")
    csv(pd.DataFrame(size), PRED / "interval_by_size.csv")
    print(
        tab.query("design=='cv' and variant=='complete'")
        .round(5)
        .to_string(index=False)
    )


def augmented():
    for task in ["fixed", "full"]:
        for kind in ("rq", "actual", "mixed", "resp"):
            first, second, _ = KINDS[kind]
            t, _v = index()[task]
            params = config(RQROOT / kind / task / "best.json")["parameters"]
            p = config(where(task, first) / "best.json")["params"]
            b = interval_block(t, np.arange(98), kind, p, -1, -1, True)
            count = 3 if params["jitter"] > 0 else 1
            num = b.n * count
            f = pd.DataFrame(np.c_[np.exp(b.X[:num, :5]), b.X[:num, 5]], columns=VARS)
            train, obs = sample(t, second)
            f["group"] = np.tile(train, count)
            f["copy"] = np.repeat(np.arange(count), len(train))
            if second == "events":
                raw = data()[0]
                f["sample_id"] = np.tile(raw[raw.group.isin(t)].sample_id, count)
            f["weight"] = 1.0 / count
            f["target"] = np.tile(obs, count)
            f["mu"] = b.base[:num]
            f["residual"] = b.y[:num]
            f["std_scale"] = scale(f.mu.to_numpy(), params["beta"])
            f["z"] = f.residual / f.std_scale
            np.testing.assert_allclose(f.target - f.mu, f.residual, atol=1e-13)
            csv(f, PRED / f"augmented_{task}_{kind}.csv")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--quick", action="store_true")
    args = p.parse_args()
    summarize_point(load_point(args.quick))
    summarize_q(qframes(args.quick))
    augmented()


if __name__ == "__main__":
    main()
