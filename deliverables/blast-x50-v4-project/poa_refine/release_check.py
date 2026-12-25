"""Extract privately and verify the released archives without project import fallback."""

import argparse
import csv
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

from .package import DELIVERY, ROOT


def read(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def expected(module, folder):
    sample = "poa_refine/examples/fixed_test.csv"
    env = os.environ.copy()
    env.update(
        PYTHONPATH=os.pathsep.join([str(folder), str(folder / "src")]),
        PYTHONNOUSERSITE="1",
    )
    if module == "project":
        env["BLAST_GPU"] = "cpu"

    def call(*cmd):
        subprocess.run(
            [sys.executable, *cmd], cwd=folder, env=env, check=True, timeout=1800
        )

    call(
        "-m",
        "poa_refine.predict",
        sample,
        "forecast.csv",
        "--stage",
        "fixed",
        "--method",
        "batch",
        "--details",
    )
    call(
        "-m", "poa_refine.experimental", sample, "experimental.csv", "--stage", "fixed"
    )
    call(
        "-m",
        "poa_refine.validate",
        str(folder / "blast.csv" if module == "project" else ROOT / "blast.csv"),
        "replay",
        "--stage",
        "fixed",
        "--method",
        "capmat",
    )
    call("-m", "poa_refine.moderate", sample, "moderate.csv", "--stage", "fixed")
    call(
        "-m",
        "poa_refine.validate",
        str(folder / "blast.csv" if module == "project" else ROOT / "blast.csv"),
        "replay_light",
        "--stage",
        "fixed",
        "--method",
        "lightmat",
    )
    truth = ROOT / "poa_refine/results"
    replay = read(truth / "replay/fixed/batch/conditions.csv")
    target = {row["members"]: row for row in replay if row["subset"] == "new"}
    estimates = read(folder / "forecast.csv")
    assert len(estimates) == 20 and set(target) == {r["sample_id"] for r in estimates}
    qcols = [c for c in estimates[0] if c.startswith(("typical_", "event_"))] + [
        "x50_typical_m"
    ]
    assert len(qcols) == 59
    errors = [
        abs(float(a[c]) - float(target[a["sample_id"]][c]))
        for a in estimates
        for c in qcols
    ]
    for kind, n, columns in [
        ("scores", 8, ["N", "rmse_m", "mae_m", "r2", "bias_m"]),
        ("conditions", 98, ["lightmat_m", "light_m", "mean_m", "typical_m"]),
        ("observations", 110, ["lightmat_m", "light_m", "x50_m", "error_event_m"]),
    ]:
        expected_rows = read(truth / "replay/fixed/lightmat" / (kind + ".csv"))
        actual_rows = read(folder / "replay_light" / (kind + ".csv"))
        assert len(expected_rows) == len(actual_rows) == n
        for r, s in zip(expected_rows, actual_rows, strict=True):
            assert r["subset"] == s["subset"]
            assert r.get("target") == s.get("target")
            errors.extend(abs(float(r[k]) - float(s[k])) for k in columns)
    ref = {
        r["members"]: r for r in read(truth / "core/fixed.csv") if r["role"] == "test"
    }
    extra = read(folder / "experimental.csv")
    keys = [k for k in extra[0] if k.endswith("_m")]
    assert len(keys) == 7 and len(extra) == 20
    errors.extend(
        abs(float(r[k]) - float(ref[r["sample_id"]][k[:-2]]))
        for r in extra
        for k in keys
    )
    alt = read(folder / "moderate.csv")
    direct = {
        r["sample_id"]: r
        for r in read(truth / "moderate/fixed_replay.csv")
        if r["batch_id"] == "test"
    }
    extended = [k for k in alt[0] if k.endswith("_m")]
    assert len(extended) == 7 and len(alt) == len(direct) == 20
    errors.extend(
        abs(float(r[k]) - float(direct[r["sample_id"]][k]))
        for r in alt
        for k in extended
    )
    actual = read(folder / "replay/scores.csv")
    previous = read(truth / "replay/fixed/capmat/scores.csv")
    assert len(actual) == len(previous) == 6
    for a, b in zip(actual, previous, strict=True):
        for col in a:
            if a[col] != b[col]:
                errors.append(abs(float(a[col]) - float(b[col])))
    check = """
from pathlib import Path
import numpy as np
import pandas as pd
import sys
from poa_refine import predict, moderate
from poa_refine.engine import EXPORTS
from poa_refine.validate import evaluate
assert Path(predict.__file__).resolve().is_relative_to(Path.cwd())
data=pd.read_csv(sys.argv[1])
files=Path(sys.argv[2])
for stage in ["fixed","full"]:
    for method in EXPORTS:
        model=predict.Model(stage,method)
        result,groups,lines=evaluate(data,model)
        original=pd.read_csv(files/stage/method/"conditions.csv")
        cols=[c for c in groups if c.startswith(("typical_","event_"))]+["x50_typical_m"]
        assert len(groups)==len(original)==98 and len(lines)==110
        np.testing.assert_allclose(groups[cols],original[cols],atol=1.e-12,rtol=0)
    known=pd.read_csv(files.parent/"moderate"/(stage+"_replay.csv"))
    inp=data.drop_duplicates(predict.COLUMNS)[predict.COLUMNS].copy()
    inp["batch_id"]=known.batch_id.to_numpy()
    loaded=moderate.load(stage)
    replay=moderate.predict(inp,*loaded)
    keys=[m+"_m" for m in [*moderate.CASES,*moderate.SINGLE]]
    np.testing.assert_allclose(replay[keys],known[keys],atol=1.e-12,rtol=0)
    singles=moderate.predict(inp,*loaded,single_only=True)
    np.testing.assert_allclose(singles[keys[-3:]],known[keys[-3:]],atol=1.e-12,rtol=0)
print("Replayed 12 fitted interval models and 7 supplementary estimators in both stages")
"""
    call("-c", check, str(ROOT / "blast.csv"), str(truth / "replay"))
    if module == "project":
        call("-m", "repeat_check.check")
        call(
            "-m",
            "poa_refine.verify",
            "--workers",
            "4",
            "--parts",
            "targets",
            "scores",
            "point",
            "bounded",
            "interval",
            "bounded_interval",
            "lightmat",
        )
        call(
            "-c",
            "from poa_refine import document,figures,workbook,kriging,gp_nested; print('Research imports OK')",
        )
        call("-m", "poa_refine.core")
        call("-m", "poa_refine.core", "--bounded")
        call("-m", "poa_refine.light_score", "--core")
        call("-m", "poa_refine.check_moderate", "--workers", "4")
        call("-m", "poa_refine.workbook", "--check")
        call(
            "-c",
            "from poa_refine.office import pdfcheck, inspect; from poa_refine.display import BOOK, NAME, OUT; inspect(BOOK); pdfcheck(OUT/(NAME+'.pdf'))",
        )
    assert max(errors) < 1.0e-12
    return {
        "max_error_from_cli_csv": max(errors),
        "numeric_checks": len(errors),
        "new_conditions": len(estimates),
        "models_replayed": 12,
        "experimental_predictions": len(keys),
        "moderate_predictions": len(extended),
    }


def run(kind):
    path = DELIVERY / f"blast-x50-v4-{kind}.zip"
    with tempfile.TemporaryDirectory(prefix="x50-archive-") as temp:
        work = Path(temp)
        with zipfile.ZipFile(path) as arc:
            files = arc.namelist()
            assert len(files) == len(set(files))
            assert all(
                not Path(p).is_absolute() and ".." not in Path(p).parts for p in files
            )
            assert ("blast.csv" in files) == (kind == "project")
            arc.extractall(work)
        paths = set()
        for line in (work / "MANIFEST.sha256").read_text().splitlines():
            expected_hash, key = line.split("  ", 1)
            assert key not in paths
            paths.add(key)
            with (work / key).open("rb") as handle:
                assert (
                    hashlib.file_digest(handle, "sha256").hexdigest() == expected_hash
                ), key
        assert paths == set(files) - {"MANIFEST.sha256"}
        links = 0
        for key in sorted(paths):
            if not key.endswith(".md"):
                continue
            page = work / key
            for url in re.findall(r"\]\(([^)\n]+)\)", page.read_text(encoding="utf-8")):
                if url.startswith(("https://", "http://", "mailto:", "#")):
                    continue
                rel = (page.parent / url.split("#")[0]).resolve()
                assert rel.is_relative_to(work) and rel.exists(), (key, url)
                links += 1
        stats = expected(kind, work)
        stats["manifest_verified"] = len(paths)
        stats["links_checked"] = links
    with path.open("rb") as f:
        stats.update(
            files=len(files),
            sha256=hashlib.file_digest(f, "sha256").hexdigest(),
            archive=path.name,
        )
    output = DELIVERY / f"v4-{kind}-check.json"
    output.write_text(json.dumps(stats, indent=2, ensure_ascii=False) + "\n")
    print(stats)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("kind", choices=["predict", "project"])
    run(cli.parse_args().kind)
