"""Selected variant of the frozen batch predictor. Never write into a prior release."""

import gzip
import traceback
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial
from pathlib import Path
from time import monotonic
from unittest.mock import patch

import numpy as np

from poa_refine import interval, learner
from poa_refine.base import arrays, tasks
from poa_typical import pelican
from poa_typical.base import SEED, config, data, digest, write

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
POINT = OUT / "point"
INTERVAL = OUT / "interval"
MODELS = ROOT / "models"
OPTIMIZER = "POA-diverse"
METHOD = "batch"
OLD = tuple(f"cv_{i:02}_{k}" for i in range(20) for k in range(5))
FRESH = tuple(f"fresh_{i:02}_{k}" for i in range(20) for k in range(5))
KEYS = ("fixed", "full") + OLD + FRESH
FORMS = ("typical", "event")


def train_one(key, mode="all", root=ROOT):
    assert key in KEYS and SEED == 20260 and pelican.BUDGET == 240
    start = monotonic()
    point = root / "results" / "point"
    interval_root = root / "results" / "interval"
    models = root / "models"
    dest = point / METHOD / key
    output = dest / "best.json"
    # The frozen learner passes each candidate's loss into this generator.
    # Only the optimizer and new artifact locations change. All patches are local
    # to one worker and are restored before the next task starts.
    if mode in ("all", "point"):
        with patch.multiple(
            learner,
            POINT=point,
            MODELS=models,
            search=partial(pelican.search, seed=SEED, diverse=True),
        ):
            learner.work((key, METHOD, False))
    best = config(output)
    assert best["seed"] == SEED and best["budget"] == 240
    assert best["trace_sha256"] == digest(dest / "trace.csv")
    assert best.get("optimizer", OPTIMIZER) == OPTIMIZER
    if "optimizer" not in best:
        best.update(optimizer=OPTIMIZER, diverse=True)
        write(output, best)
    if key in ("fixed", "full"):
        ar = arrays(tasks()[key][0])
        assert len(ar[0]) == (78 if key == "fixed" else 98)
        saved = models / key / "centres.npz"
        fields = dict(zip(("x", "y", "n", "a", "h"), ar, strict=True))
        if not saved.exists():
            np.savez_compressed(saved, **fields)
        with np.load(saved, allow_pickle=False) as actual:
            for name, values in fields.items():
                np.testing.assert_array_equal(actual[name], values)
        assert (models / key / "batch.ubj").is_file()
    print("point", key, best["code"], round(monotonic() - start, 2), flush=True)
    if mode in ("all", "interval"):
        with patch.multiple(
            interval, POINT=point, INTERVAL=interval_root, MODELS=models
        ):
            for target in FORMS:
                interval.job((key, METHOD, target, False))
                info = config(interval_root / METHOD / target / key / "best.json")
                assert (
                    info["tree_sha256"] == best["trace_sha256"] and info["trials"] == 32
                )
                print(
                    "interval", key, target, round(monotonic() - start, 2), flush=True
                )
    if root != ROOT:
        outputs = [dest / name for name in ("pred.csv", "trace.csv", "inner.csv.gz")]
        for target in FORMS:
            outputs.extend(
                interval_root / METHOD / target / key / name
                for name in ("pred.csv.gz", "trials.csv", "inner.csv.gz")
            )
        for file in outputs:
            prior = ROOT / file.relative_to(root)
            if file.suffix == ".gz":
                assert gzip.decompress(prior.read_bytes()) == gzip.decompress(
                    file.read_bytes()
                ), file
            else:
                assert digest(file) == digest(prior), file
        print("reproduced", key, len(outputs), flush=True)
    return key


def run():
    if not __debug__:
        raise RuntimeError("请勿使用 -O 关闭复核。")
    ap = ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--mode", choices=["all", "point", "interval"], default="all")
    ap.add_argument("--keys", nargs="+")
    ap.add_argument(
        "--reproduce",
        type=Path,
        help="在新目录重新训练，逐一比对存档的搜索及预测文件。",
    )
    args = ap.parse_args()
    keys = args.keys or KEYS
    assert len(keys) == len(set(keys)) and set(keys) <= set(KEYS)
    if args.reproduce is not None:
        if args.mode != "all" or args.reproduce.exists() or args.reproduce.is_symlink():
            ap.error("独立复现需要新目录，且 --mode 应为 all。")
        root = args.reproduce.resolve()
    else:
        root = ROOT
    (root / "results").mkdir(exist_ok=True, parents=True)
    data()
    tasks()
    write(
        root / "results" / "search.json",
        {
            "optimizer": OPTIMIZER,
            "diverse": True,
            "population": 12,
            "seed": SEED,
            "budget": pelican.BUDGET,
            "initial_fixed": pelican.INITIAL,
            "space": pelican.SPACE,
            "point": "batch",
            "interval": "TPE + RQ-LightGBM",
            "quantile_space": interval.SPACE,
            "quantile_trials": interval.TRIALS,
            "quantile_seed": interval.SEED,
            "scales": interval.KAPPAS,
            "tau": interval.TAU,
        },
    )
    start = monotonic()
    errors = []
    with ProcessPoolExecutor(max_workers=min(args.workers, len(keys))) as pool:
        jobs = {pool.submit(train_one, key, args.mode, root): key for key in keys}
        for i, future in enumerate(as_completed(jobs), 1):
            if (exc := future.exception()) is None:
                name = future.result()
                print(
                    "done",
                    i,
                    len(keys),
                    name,
                    round(monotonic() - start, 2),
                    flush=True,
                )
            else:
                print("ERROR", jobs[future], exc, flush=True)
                traceback.print_exception(exc)
                errors.append(jobs[future])
    if errors:
        raise RuntimeError(errors)


if __name__ == "__main__":
    run()
