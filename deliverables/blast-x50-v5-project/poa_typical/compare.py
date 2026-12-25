"""Compare an independently trained core run to this release, excluding timing and machine metadata."""

import argparse
import hashlib
import json
from pathlib import Path

from .base import DIR, OUT, digest, group, index


def reference_files():
    for folder, trace, inner, pred in [
        ("point/poa", "trace.csv", "inner.csv", "pred.csv"),
        ("interval/rq", "trials.csv", "inner.csv.gz", "pred.csv.gz"),
        ("interval/actual", "trials.csv", "inner.csv.gz", "pred.csv.gz"),
    ]:
        for key in index():
            if group(key) in ("fixed", "full", "cv"):
                for name in (trace, inner, pred):
                    yield OUT / folder / key / name
    for stage in ("fixed", "full"):
        yield DIR / "models" / stage / "poa.ubj"
        for method in ("rq", "actual"):
            yield from sorted((DIR / "models" / stage / method).glob("*"))
    for name in ("core", "adjusted"):
        yield from sorted((OUT / name).glob("*.csv"))


def compare(project):
    root = (project / "poa_typical").resolve()
    if not root.is_dir() or root == DIR.resolve():
        raise ValueError("请传入另一个已运行 core 的项目根目录。")
    files = {}
    changed = []
    for file in reference_files():
        rel = file.relative_to(DIR)
        new = root / rel
        files[rel.as_posix()] = digest(file)
        if not new.is_file() or digest(new) != files[rel.as_posix()]:
            changed.append(str(rel))
    assert len(files) == 241
    manifest = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    return {
        "file_count": len(files),
        "manifest_sha256": manifest,
        "changed": changed,
        "passed": not changed,
        "expected": files,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("--output", type=Path)
    a = parser.parse_args()
    result = compare(a.project)
    print({k: v for k, v in result.items() if k != "expected"})
    if a.output:
        with a.output.open("x", encoding="utf-8") as handle:
            json.dump(result, handle, indent=2)
            handle.write("\n")
    if not result["passed"]:
        raise SystemExit(
            "Some bytes differ. Check the recorded versions, CPU, and per-row numerical differences."
        )
