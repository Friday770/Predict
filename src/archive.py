"""Package offline predictors and an auditable project, then test unpacked copies."""

import argparse
import hashlib
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

from prepare import ROOT

DIR = ROOT / "deliverables"


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def collect(kind):
    common = ["predict.py", "预测说明.md", "requirements-inference.txt"]
    if kind == "predict":
        files = common + [
            "src/weighted.py",
            "src/shape.py",
            "src/smooth.py",
            "src/material.py",
            "src/material_smooth.py",
        ]
        dirs = ["models", "examples"]
    else:
        files = common + [
            ".gitignore",
            "README.md",
            "实验报告.md",
            "论文方法总结.md",
            "blast.csv",
            "基于先验约束的XGBoost爆破块度预测与区间预测.pdf",
            "env.sh",
            "run.sh",
            "requirements.txt",
        ]
        dirs = ["src", "examples", "models", "data", "results"]
    items = [ROOT / p for p in files]
    for folder in dirs:
        items.extend(
            p
            for p in (ROOT / folder).rglob("*")
            if p.is_file()
            and not p.is_symlink()
            and "__pycache__" not in p.parts
            and not p.name.startswith((".", "~"))
            and ".tmp" not in p.name
            and not p.name.endswith(".pyc")
        )
    assert all(p.exists() for p in items)
    return sorted(set(items))


def build(kind):
    name = "blast-x50-" + kind
    target = DIR / f"{name}.zip"
    temp = target.with_suffix(".tmp.zip")
    hashes = []
    with ZipFile(temp, "w", compression=ZIP_DEFLATED, compresslevel=5) as z:
        for p in collect(kind):
            member = p.relative_to(ROOT).as_posix()
            z.write(p, f"{name}/{member}")
            hashes.append(f"{digest(p)}  {member}\n")
        z.writestr(name + "/MANIFEST.sha256", "".join(hashes))
    with TemporaryDirectory(dir=ROOT / ".cache") as td:
        dest = Path(td) / name
        with ZipFile(temp) as z:
            assert z.testzip() is None
            z.extractall(td)
        for line in (dest / "MANIFEST.sha256").read_text().splitlines():
            check, file = line.split("  ", 1)
            assert digest(dest / file) == check
        env = dict(os.environ)
        env.pop("PYTHONPATH", None)
        env["CUDA_VISIBLE_DEVICES"] = ""
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        for stage, prefix in [("final", ""), ("heldout", "heldout_")]:
            out = Path(td) / f"smoke-{stage}.csv"
            subprocess.run(
                [
                    sys.executable,
                    str(dest / "predict.py"),
                    str(dest / "examples" / (prefix + "inputs.csv")),
                    "--stage",
                    stage,
                    "--model",
                    "all",
                    "-o",
                    str(out),
                ],
                cwd=td,
                env=env,
                check=True,
            )
            assert (
                out.read_bytes()
                == (dest / "examples" / (prefix + "outputs.csv")).read_bytes()
            )
        if kind == "project":
            env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env["PATH"]
            subprocess.run(["bash", "run.sh", "verify"], cwd=dest, env=env, check=True)
    temp.replace(target)
    print(
        f"Verified {target.name}, {target.stat().st_size:,} bytes, {len(hashes)} files."
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=["predict", "project", "both"], default="both")
    opt = ap.parse_args()
    if not __debug__:
        raise RuntimeError("Integrity checks require Python without -O.")
    DIR.mkdir(exist_ok=True)
    (ROOT / ".cache").mkdir(exist_ok=True)
    for item in ["predict", "project"] if opt.kind == "both" else [opt.kind]:
        build(item)
    paths = [DIR / f"blast-x50-{kind}.zip" for kind in ["predict", "project"]]
    if all(p.exists() for p in paths):
        (DIR / "SHA256SUMS").write_text(
            "".join(f"{digest(p)}  {p.name}\n" for p in paths)
        )
