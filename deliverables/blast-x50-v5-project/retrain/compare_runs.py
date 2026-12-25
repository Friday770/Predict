"""Compare deterministic numerical files from two independent two-shard executions."""

import argparse
import hashlib
import json
from pathlib import Path

from retrain.base import ROOT


def files(root):
    paths = {}
    for name in ("examples", "processed", "results", "models"):
        for f in sorted((root / "retrain" / name).rglob("*")):
            if f.name == "speed.csv" or not f.is_file():
                continue
            if f.name != "manifest.json" and f.suffix not in (
                ".csv",
                ".gz",
                ".npz",
                ".ubj",
            ):
                continue
            paths[f.relative_to(root).as_posix()] = hashlib.sha256(
                f.read_bytes()
            ).hexdigest()
    return paths


def hardware(root):
    d = root / "retrain/results"
    shards = json.loads((d / "swarm/configuration.json").read_text())["shards"]
    records = []
    for relative in [
        *[f"swarm/worker_{k}" for k in range(shards)],
        "factors/search",
        "batch/swarm_run",
        "consensus/swarm_run",
    ]:
        r = json.loads((d / (relative + ".json")).read_text(encoding="utf8"))
        records.append(
            {"stage": relative, "device": r.get("device"), "gpu": r.get("gpu")}
        )
    return records


def compare(other):
    other = other.expanduser().resolve()
    if other == ROOT or not (other / "retrain/models/final/manifest.json").is_file():
        raise ValueError("需指定另一份已完成训练的项目根目录。")
    a, b = files(ROOT), files(other)
    diff = sorted(k for k in a.keys() | b.keys() if a.get(k) != b.get(k))
    if diff:
        raise ValueError(f"{len(diff)} files differ, examples {diff[:6]}")
    print(
        json.dumps(
            {
                "scope": "CSV, gzip, NPZ, UBJ and deployment manifests. Excludes benchmark timings, reports, run logs and device metadata.",
                "first_run": hardware(ROOT),
                "second_run": hardware(other),
                "identical_files": len(a),
                "different_files": len(diff),
                "counts": {
                    k: sum(p.startswith("retrain/" + k + "/") for p in a)
                    for k in ("models", "examples", "processed", "results")
                },
                "combined_sha256": hashlib.sha256(
                    json.dumps(a, sort_keys=True).encode()
                ).hexdigest(),
                "important": {
                    k: a[k]
                    for k in (
                        "retrain/results/scorecard.csv",
                        "retrain/processed/changes_110.csv",
                        "retrain/models/final/manifest.json",
                        "retrain/results/consensus/swarm_predictions.csv.gz",
                        "retrain/results/review/common_predictions.csv.gz",
                        "retrain/results/tpe/trajectory.csv.gz",
                    )
                },
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("other", type=Path)
    compare(cli.parse_args().other)
