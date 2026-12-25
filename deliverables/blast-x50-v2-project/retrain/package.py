"""Write portable V2 bundles. A fresh copy contains only the inputs and code needed to refit."""

import argparse
import hashlib
import re
import shutil
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "deliverables"
LIGHT = (
    "__init__",
    "forecast",
    "validate",
    "sanity",
    "refit",
    "batch_mix",
    "clean",
    "components",
    "consensus",
    "domain",
    "methods",
    "mix",
    "offset",
    "power",
    "strata",
)
BASE = {
    "blast.csv",
    "env.sh",
    "src/material.py",
    "src/weighted.py",
    "src/smooth.py",
    "examples/calibration_template.csv",
    "examples/inputs.csv",
    "examples/heldout_inputs.csv",
}
STUDY = {
    "data/groups.csv",
    "data/near_pairs.csv",
    "data/splits.csv",
    "src/select_gpu.py",
    "results/evaluation/nested/predictions.csv",
    "基于先验约束的XGBoost爆破块度预测与区间预测.pdf",
    "论文方法总结.md",
}


def list_files(folder):
    return {
        p.relative_to(ROOT).as_posix()
        for p in (ROOT / folder).rglob("*")
        if p.is_file()
        and not p.is_symlink()
        and "__pycache__" not in p.parts
        and not any(c.startswith(".") for c in p.relative_to(ROOT).parts)
        and not any(z in p.name for z in [".tmp", ".part", ".pyc"])
    }


def inputs():
    return (
        BASE
        | STUDY
        | {
            f
            for f in list_files("retrain")
            if f.count("/") == 1 and f.endswith((".py", ".sh", ".txt", ".md"))
        }
        | {
            "retrain/processed/adjusted_only/README.md",
            "retrain/logs/reproduction.json",
        }
    )


def fresh(dest):
    dest = dest.expanduser().resolve()
    chosen = inputs()
    dest.mkdir(parents=True, exist_ok=False)
    for name in sorted(chosen):
        out = dest / name
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / name, out)
    print("Copied", len(chosen), "input and code files to", dest)


def portable():
    chosen = (
        BASE
        | {f"retrain/{name}.py" for name in LIGHT}
        | {
            "retrain/README.md",
            "retrain/requirements-predict.txt",
            "retrain/方案.md",
            "retrain/实验报告.md",
            "retrain/logs/verify.log",
            "retrain/logs/reproduction.json",
            "retrain/requirements.txt",
        }
    )
    for path in ("models", "examples", "processed", "results/figures"):
        chosen |= list_files("retrain/" + path)
    # Include the audit tables linked in the report, without the training caches.
    for f in list_files("retrain/results"):
        if f.endswith((".csv", ".xlsx", ".pdf", ".json")) and f.count("/") <= 3:
            chosen.add(f)
    for path in (
        "contrast/predictions.csv.gz",
        "tpe/trajectory.csv.gz",
        "review/common_predictions.csv.gz",
        "consensus/swarm_predictions.csv.gz",
    ):
        chosen.add("retrain/results/" + path)
    return chosen


def intro(kind):
    title = "研究与复现包" if kind == "project" else "结果与预测包"
    text = f"""# 爆破块度 X50 第二轮重训　{title}

[六页简报](retrain/results/X50重训简报.pdf) · [逐次结果与计分公式](retrain/results/X50重训结果.xlsx) · [实验报告](retrain/实验报告.md) · [调整表说明](retrain/processed/adjusted_only/README.md) · [预测与轻量重训](retrain/README.md)

默认模型 point 面向实测均值。consensus 面向经过平滑的典型值。两者的分数不可互换。原始实测和修改后的建模数据分开保存。固定留出仅为历史回放。

在本目录、Python 3.12 环境中执行以下命令。

    python -m pip install -r retrain/requirements-predict.txt
    python -m retrain.sanity
    python -m retrain.forecast examples/inputs.csv --model compare -o predictions.csv
"""
    if kind == "project":
        text += """
完整研究环境使用 retrain/requirements.txt。各阶段依赖及运行顺序见 retrain/run.sh。执行以下命令检查结果或在一个尚未创建的目录中从头复现。出图需要中文字体。

    python -m pip install -r retrain/requirements.txt
    bash retrain/run.sh verify
    bash retrain/run.sh fresh ../x50-reproduced

[论文原件](基于先验约束的XGBoost爆破块度预测与区间预测.pdf) · [论文方法概述](论文方法总结.md) · [实验过程](retrain/方案.md)
"""
    else:
        text += """
本包提供完整部署模型、历史回放、调整表和九种固定方案的轻量重训。完整粒子群、TPE 和内外层搜索代码及缓存保存在研究与复现包。
"""
    return text.encode("utf8")


def make(kind):
    name = f"blast-x50-v2-{kind}"
    target = TARGET / (name + ".zip")
    tmp = target.with_suffix(".tmp.zip")
    chosen = (BASE | STUDY | list_files("retrain")) if kind == "project" else portable()
    with ZipFile(tmp, "w", compression=ZIP_DEFLATED, compresslevel=5) as z:
        z.writestr(name + "/README.md", intro(kind))
        for f in sorted(chosen):
            p = ROOT / f
            if not p.is_file() or p.is_symlink():
                raise ValueError(f)
            if p.suffix == ".md":
                for link in re.findall(r"\]\(([^)]+)\)", p.read_text(encoding="utf8")):
                    if link.startswith(("http", "#")):
                        continue
                    dest = (
                        (p.parent / link.split("#", 1)[0])
                        .resolve()
                        .relative_to(ROOT)
                        .as_posix()
                    )
                    assert dest in chosen, (f, link, dest)
            code = (
                ZIP_STORED
                if p.suffix in (".gz", ".npz", ".png", ".xlsx", ".pdf")
                else ZIP_DEFLATED
            )
            z.write(p, name + "/" + f, compress_type=code)
    with ZipFile(tmp) as archive:
        assert (
            archive.testzip() is None
            and len(set(archive.namelist())) == len(chosen) + 1
        )
    tmp.replace(target)
    print(
        "Checked", target.name, "files", len(chosen) + 1, "bytes", target.stat().st_size
    )
    with target.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest() + "  " + target.name + "\n"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--fresh", type=Path, help="copy code and inputs to a new directory")
    args = p.parse_args()
    if args.fresh:
        fresh(args.fresh)
        return
    TARGET.mkdir(exist_ok=True)
    manifest = "".join(make(k) for k in ("predict", "project"))
    (TARGET / "SHA256SUMS-v2").write_text(manifest, encoding="utf8")


if __name__ == "__main__":
    main()
