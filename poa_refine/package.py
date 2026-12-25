"""Self-contained portable predictor or full research package. No external upload."""

import argparse
import hashlib
import shutil
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DELIVERY = ROOT / "deliverables"
LEAN = [
    "src/weighted.py",
    "retrain/__init__.py",
    "retrain/strata.py",
    "retrain/clean.py",
    "retrain/components.py",
    "retrain/mix.py",
    "retrain/batch_mix.py",
    "retrain/consensus.py",
    "poa_typical/__init__.py",
    "poa_typical/predict.py",
    "poa_typical/validate.py",
    "poa_typical/distribution.py",
]
RUNNER = [
    "__init__.py",
    "predict.py",
    "engine.py",
    "direction.py",
    "experimental.py",
    "validate.py",
    "adapt.py",
    "local.py",
    "candidates.py",
    "batch.py",
    "bounded.py",
    "gp_engine.py",
    "moderate.py",
    "final_model.py",
    "预测说明.md",
    "requirements-inference.txt",
]
OLD_REFS = [
    "outer_targets.csv.gz",
    "inner_targets.csv.gz",
    "review/point_all.csv.gz",
    "review/interval_metrics.csv",
    "resplit/predictions.csv.gz",
]
DATA = [
    "data/groups.csv",
    "data/near_pairs.csv",
    "blast.csv",
    "env.sh",
    "requirements.txt",
    "src/prepare.py",
    "src/select_gpu.py",
    "retrain/base.py",
    "论文方法总结.md",
    "基于先验约束的XGBoost爆破块度预测与区间预测.pdf",
]


def assets(root):
    return [
        a
        for a in root.rglob("*")
        if a.is_file()
        and not a.name.startswith(".")
        and not a.is_symlink()
        and ".tmp" not in a.name
        and ".pending." not in a.name
        and "__pycache__" not in str(a)
    ]


def sources():
    items = [ROOT / a for a in LEAN + DATA]
    items.extend((ROOT / "poa_typical").glob("*.py"))
    for suffix in ("*.py", "*.md"):
        items.extend((ROOT / "repeat_check").glob(suffix))
    items.extend(
        a
        for a in HERE.iterdir()
        if a.is_file()
        and a.suffix in [".py", ".md", ".txt", ".sh"]
        and a.name != "实验报告.md"
    )
    return items


def historical():
    old = ROOT / "poa_typical" / "results"
    refs = [old / s for s in OLD_REFS]
    for method in ["poa", "mixed"]:
        for name in ["pred.csv", "best.json", "trace.csv"]:
            refs.extend((old / "point" / method).glob("*/" + name))
    return refs


def init(folder, with_refs):
    folder.mkdir(parents=True, exist_ok=False)
    for path in set(sources() + (historical() if with_refs else [])):
        to = folder / path.relative_to(ROOT)
        to.parent.mkdir(exist_ok=True, parents=True)
        shutil.copy2(path, to)


def payload(f):
    if f.is_symlink() or not f.is_file():
        raise ValueError(f)
    info = zipfile.ZipInfo.from_file(f, f.relative_to(ROOT).as_posix())
    content = f.read_bytes()
    if len(content) != info.file_size:
        raise ValueError(f"File changed during packaging: {f}")
    return info, content


def build(lean=True):
    members = assets(HERE / "examples") + assets(HERE / "models")
    if lean:
        members.extend(ROOT / n for n in LEAN)
        members.extend(HERE / n for n in RUNNER)
        members = [f for f in members if f.name not in {"eprior.ubj", "capped.ubj"}]
    else:
        members.extend(
            sources()
            + historical()
            + [HERE / "实验报告.md"]
            + assets(HERE / "results")
            + assets(ROOT / "repeat_check" / "results")
        )
    members = sorted(set(members))
    intro = "# X50 典型值预测 · 第四轮\n\n"
    if not lean:
        intro += (
            "[实验报告](poa_refine/实验报告.md) · [运行与复现](poa_refine/README.md) · "
            "[重复实测补充检验](repeat_check/README.md) · "
        )
    intro += "[离线预测与验证](poa_refine/预测说明.md)\n\n请在本文件所在目录执行命令。模型包含局部估计所需的工况和均值。\n"
    intro += "\n在 Linux 解压后可运行 `sha256sum -c MANIFEST.sha256` 校验所有文件。\n"
    dest = DELIVERY / ("blast-x50-v4-" + ("predict" if lean else "project") + ".zip")
    dest.parent.mkdir(exist_ok=True, parents=True)
    tmp = dest.with_suffix(".tmp.zip")
    with zipfile.ZipFile(
        tmp, mode="w", compression=zipfile.ZIP_DEFLATED, compresslevel=5
    ) as ar:
        ar.writestr("README.md", intro)
        manifest = [hashlib.sha256(intro.encode()).hexdigest() + "  README.md"]
        with ThreadPoolExecutor(max_workers=6) as pool:
            for start in range(0, len(members), 96):
                for info, content in pool.map(payload, members[start : start + 96]):
                    manifest.append(
                        hashlib.sha256(content).hexdigest() + "  " + info.filename
                    )
                    ar.writestr(
                        info,
                        content,
                        compress_type=zipfile.ZIP_DEFLATED,
                        compresslevel=5,
                    )
                if start and start % 3072 == 0:
                    print("packed", start, "/", len(members))
        ar.writestr("MANIFEST.sha256", "\n".join(manifest) + "\n")
    with zipfile.ZipFile(tmp) as ar:
        assert ar.testzip() is None and len(set(ar.namelist())) == len(members) + 2
        assert ("blast.csv" in ar.namelist()) != lean
    tmp.replace(dest)
    print(dest.name, len(members) + 2, "files", dest.stat().st_size, "bytes")


def checksums():
    lines = []
    for f in sorted(DELIVERY.glob("blast-x50-v4-*.zip")):
        if ".tmp." in f.name:
            continue
        with f.open("rb") as handle:
            lines.append(
                hashlib.file_digest(handle, "sha256").hexdigest() + "  " + f.name
            )
    (DELIVERY / "SHA256SUMS-v4").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("mode", choices=["lean", "project", "all", "init"])
    cli.add_argument("--path", type=Path)
    cli.add_argument("--refs", action="store_true")
    opt = cli.parse_args()
    if opt.mode == "init":
        if opt.path is None:
            cli.error("--path required")
        init(opt.path, opt.refs)
    else:
        if opt.mode in ["lean", "all"]:
            build(True)
        if opt.mode in ["project", "all"]:
            build(False)
        checksums()
