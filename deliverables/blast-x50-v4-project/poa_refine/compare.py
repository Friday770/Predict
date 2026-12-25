"""Compare the clean core rebuild with the original fit, ignoring elapsed time."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd

from poa_typical.base import csv, digest, write

from .base import HERE, OUT
from .bounded import LIMITS
from .core import KEYS
from .engine import METHODS


def expected(bounded):
    models = LIMITS if bounded else METHODS
    for key in KEYS:
        for method in models:
            if method != "guarded":
                base = Path("results/point") / method / key
                for file in ("trace.csv", "inner.csv.gz", "pred.csv", "best.json"):
                    yield "point", base / file
            if bounded and method != "capmat":
                continue
            for target in ("typical", "event"):
                base = Path("results/interval") / method / target / key
                for file in ("trials.csv", "inner.csv.gz", "pred.csv.gz", "best.json"):
                    yield "interval", base / file
    for stage in ("full", "fixed"):
        for p in sorted((HERE / "models" / stage).rglob("*")):
            leaf = p.relative_to(HERE / "models" / stage).parts[0]
            if p.suffix in (".json", ".txt", ".npz", ".ubj") and (
                leaf in models
                or leaf in [m + ".ubj" for m in models]
                or leaf == "centres.npz"
            ):
                yield "model", p.relative_to(HERE)
    for path in ("metrics.csv", "predictions.csv"):
        yield (
            "summary",
            Path("results/standalone_limited" if bounded else "results/standalone")
            / path,
        )
    yield "input", Path("examples/fixed_test.csv")


def compare(a, b):
    identical = digest(a) == digest(b)
    if identical:
        return "identical", 0.0
    if a.name == "best.json":

        def norm(path):
            v = json.loads(path.read_text())
            v.pop("seconds", None)
            return v

        assert norm(a) == norm(b), a
        return "same_except_runtime", 0.0
    if a.suffix == ".gz" and gzip.decompress(a.read_bytes()) == gzip.decompress(
        b.read_bytes()
    ):
        return "same_uncompressed", 0.0
    if a.suffix == ".npz":
        with np.load(a, allow_pickle=False) as x, np.load(b, allow_pickle=False) as y:
            assert set(x.files) == set(y.files)
            for key in x.files:
                np.testing.assert_array_equal(x[key], y[key])
        return "same_arrays", 0.0
    if a.suffix in (".csv", ".gz"):
        x, y = [pd.read_csv(p, float_precision="round_trip") for p in (a, b)]
        pd.testing.assert_frame_equal(x, y, rtol=0, atol=1e-12)
        diff = (x.select_dtypes("number") - y.select_dtypes("number")).abs().max().max()
        return "same_values", float(diff)
    raise ValueError(f"Different model payload at {a}")


def expected_light():
    for key in KEYS:
        for filename in ("trace.csv", "inner.csv.gz", "pred.csv", "best.json"):
            yield "point", Path("results/point/lightmat") / key / filename
    for stage in ("full", "fixed"):
        yield "model", Path("models") / stage / "lightmat.ubj"
        yield "model", Path("models") / stage / "centres.npz"
    for name in ("metrics.csv", "predictions.csv.gz", "fixed.csv"):
        yield "summary", Path("results/standalone_light") / name
    yield "input", Path("examples/fixed_test.csv")


def run(folder, bounded=False, light=False):
    src = folder.resolve() / "poa_refine"
    if not src.is_dir() or src.samefile(HERE):
        raise ValueError("Use the root of a separate, completed core run.")
    assert digest(src.parent / "blast.csv") == digest(HERE.parent / "blast.csv")
    records = []
    for family, rel in expected_light() if light else expected(bounded):
        a, b = HERE / rel, src / rel
        status, delta = compare(a, b)
        records.append(
            {
                "category": family,
                "file": rel.as_posix(),
                "status": status,
                "max_abs_error": delta,
                "sha256": digest(a),
                "clean_sha256": digest(b),
            }
        )
    table = pd.DataFrame(records)
    dest = OUT / (
        "rebuild_light" if light else "rebuild_limited" if bounded else "rebuild"
    )
    assert table.file.is_unique and len(table[table.category == "model"]) == (
        4 if light else 88 if bounded else 410
    )
    csv(table, dest / "files.csv")
    counts = table.groupby(["category", "status"]).size().unstack(fill_value=0)
    summary = {
        "files": len(table),
        "point_searches": len(KEYS) * (1 if light else 3 if bounded else 4),
        "interval_searches": len(KEYS) * (0 if light else 2 if bounded else 10),
        "max_abs_error": table.max_abs_error.max(),
        "checks": counts.to_dict("index"),
    }
    write(dest / "summary.json", summary)
    print(counts.to_string())
    print("max numeric error", summary["max_abs_error"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    which = p.add_mutually_exclusive_group()
    which.add_argument("--bounded", action="store_true")
    which.add_argument("--light", action="store_true")
    args = p.parse_args()
    run(args.folder, args.bounded, args.light)
