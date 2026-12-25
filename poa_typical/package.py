"""Create an isolated source workspace or validated ZIP archives from explicit file lists."""

import argparse
import hashlib
import shutil
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
OUT = BASE / "deliverables"
CLEAN = [
    "blast.csv",
    "data/groups.csv",
    "data/near_pairs.csv",
    "env.sh",
    "requirements.txt",
    "src/prepare.py",
    "src/select_gpu.py",
    "src/weighted.py",
    "retrain/__init__.py",
    "retrain/base.py",
    "retrain/clean.py",
    "retrain/consensus.py",
    "retrain/batch_mix.py",
    "retrain/components.py",
    "retrain/mix.py",
]
PROJECT = [
    "论文方法总结.md",
    "基于先验约束的XGBoost爆破块度预测与区间预测.pdf",
    "retrain/results/consensus/swarm_predictions.csv.gz",
    "retrain/results/ablation/predictions.csv.gz",
]
LIGHT = [
    "poa_typical/__init__.py",
    "poa_typical/predict.py",
    "poa_typical/distribution.py",
    "poa_typical/validate.py",
    "poa_typical/requirements-inference.txt",
    "poa_typical/预测说明.md",
    "retrain/__init__.py",
    "retrain/clean.py",
    "retrain/consensus.py",
]
BUNDLES = {
    "poa.ubj",
    "mixed.ubj",
    "resp_mixed.ubj",
    "support.json",
    "rq",
    "actual",
    "mixed",
    "mixed_actual",
    "resp",
    "resp_actual",
}


def sources():
    files = [BASE / p for p in CLEAN]
    files.extend(
        p
        for p in HERE.iterdir()
        if p.is_file()
        and p.suffix in (".py", ".sh", ".md", ".txt")
        and p.name != "实验报告.md"
    )
    return files


def init(dest):
    dest = dest.resolve()
    dest.mkdir(parents=True, exist_ok=False)
    for source in [*sources(), *[BASE / p for p in PROJECT[:2] if (BASE / p).exists()]]:
        target = dest / source.relative_to(BASE)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    print("Copied source and data to", dest)
    print("No model weights or training caches copied.")


def files(lean):
    selected = (
        [BASE / p for p in LIGHT]
        if lean
        else [
            *sources(),
            *[BASE / p for p in PROJECT if (BASE / p).exists()],
            HERE / "实验报告.md",
        ]
    )
    for root in ["examples", "models"] if lean else ["examples", "models", "results"]:
        for p in (HERE / root).rglob("*"):
            if (
                not p.is_file()
                or p.name.startswith(".")
                or ".tmp" in p.name
                or ".part." in p.name
            ):
                continue
            if (
                lean
                and root == "models"
                and p.relative_to(HERE / root).parts[1] not in BUNDLES
            ):
                continue
            selected.append(p)
    return sorted(set(selected))


def build(lean):
    name = "blast-x50-v3-" + ("predict" if lean else "project") + ".zip"
    path = OUT / name
    temp = path.with_suffix(".tmp.zip")
    start = (
        "[离线预测与复核](poa_typical/预测说明.md)"
        if lean
        else "[实验报告](poa_typical/results/X50典型值两阶段实验报告.pdf) · [复核表](poa_typical/results/X50论文方法实验复核.xlsx) · [代码与复现](poa_typical/README.md) · [离线预测](poa_typical/预测说明.md)"
    )
    intro = (
        "# X50 典型值预测\n\n" + start + "\n\n请在本文件所在的目录执行说明中的命令。\n"
    )
    members = files(lean)
    with zipfile.ZipFile(temp, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        z.writestr("README.md", intro)
        for p in members:
            if p.is_symlink():
                raise ValueError(f"Unexpected symlink {p}")
            z.write(p, p.relative_to(BASE).as_posix())
    with zipfile.ZipFile(temp) as z:
        assert z.testzip() is None and len(set(z.namelist())) == len(members) + 1
        assert ("blast.csv" in z.namelist()) != lean
    temp.replace(path)
    print(name, len(members) + 1, "files", path.stat().st_size, "bytes")
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest() + "  " + name + "\n"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--init", type=Path)
    a = parser.parse_args()
    if a.init:
        init(a.init)
    else:
        OUT.mkdir(exist_ok=True)
        lines = [build(True), build(False)]
        (OUT / "SHA256SUMS-v3").write_text("".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
