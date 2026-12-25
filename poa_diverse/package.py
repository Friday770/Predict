"""Build and validate local V5 archives from an explicit allowlist. No prior release is changed."""

import json
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DELIVERY = ROOT / "deliverables"
COMPARISON = ROOT / "comparison_v4"
HISTORY = COMPARISON / "X50对比实验成果"
MANIFEST = HISTORY / "delivery.sha256"
OLD = COMPARISON / "results"
PREDICT = {
    "src": "weighted",
    "retrain": "__init__ clean strata components",
    "poa_typical": "__init__ predict distribution",
    "poa_refine": "__init__ predict engine batch bounded direction final_model adapt local candidates",
    "poa_diverse": "__init__ predict check",
}
REFERENCES = [
    "optimizer_metrics.csv",
    "optimizer_seed_metrics.csv",
    "optimizer_predictions.csv.gz",
    "optimizer_winners.csv",
    "point_cases.csv.gz",
    "point_metrics.csv",
    "interval_quantiles.csv.gz",
    "interval_metrics.csv",
]
DATA = [
    "blast.csv",
    "data/groups.csv",
    "data/near_pairs.csv",
    "env.sh",
    "requirements.txt",
    "论文方法总结.md",
    "基于先验约束的XGBoost爆破块度预测与区间预测.pdf",
]
ARCHIVES = {
    "predict": "blast-x50-v5-predict.zip",
    "project": "blast-x50-v5-project.zip",
}
SUMS = "SHA256SUMS-v5"


def sha(b):
    return sha256(b).hexdigest()


def digest_file(path):
    with path.open("rb") as f:
        h = sha256()
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
        return h.hexdigest()


def sources(which):
    members = {
        ROOT / k / (name + ".py")
        for k, mods in PREDICT.items()
        for name in mods.split()
    }
    for folder in ("examples", "models"):
        members.update(a for a in (HERE / folder).rglob("*") if a.is_file())
    members.update(
        HERE / s
        for s in ["预测说明.md", "requirements-inference.txt", "selection.json"]
    )
    if which == "project":
        members.update(ROOT / item for item in DATA)
        members.add(MANIFEST)
        for line in MANIFEST.read_text(encoding="utf-8").splitlines():
            expected, name = line.split("  ", 1)
            source = HISTORY / name
            assert (
                source.resolve().is_relative_to(HISTORY)
                and digest_file(source) == expected
            ), name
            members.add(source)
        for folder in (*PREDICT, "comparison_v4"):
            members.update((ROOT / folder).glob("*.py"))
        members.update(HERE.glob("*.md"))
        members.update(p for p in (HERE / "results").rglob("*") if p.is_file())
        members.update(
            p
            for p in (HERE / "logs").glob("*.log")
            if p.name
            in {
                "train.log",
                "score.log",
                "verify_first.log",
                "verify_next.log",
                "verify_last.log",
                "reproduce.log",
            }
        )
        members.update(OLD / "scores" / k for k in REFERENCES)
        prior = ["fixed", *[f"cv_{i:02}_{j}" for i in range(3) for j in range(5)]]
        members.update(OLD / "optimizer" / "batch" / k / "20260.npz" for k in prior)
    result = sorted(members)
    for f in result:
        assert f.is_file() and not f.is_symlink() and f.resolve() == f, f
        assert not any(
            x.startswith(".") or x == "__pycache__" for x in f.relative_to(ROOT).parts
        )
        assert not f.name.endswith((".tmp", ".pyc", ".part")), f
    return result


def intro(which):
    s = "# 爆破块度 X50　·　V5 改进鹈鹕优化算法（POA-diverse）\n\n"
    if which == "project":
        s += (
            "[两页实验报告](poa_diverse/results/X50改进POA实验存档.pdf) · [可编辑 Word](poa_diverse/results/X50改进POA实验存档.docx) · [Excel 复核表](poa_diverse/results/X50改进POA复核表.xlsx) · [实验与复现](poa_diverse/README.md)\n\n"
            "当前方案为改进 POA 批量融合。原版 POA 的[历史对比存档](comparison_v4/X50对比实验成果/)保留了原有的实验结果，报告中的版本各自署名。\n\n"
        )
    s += (
        "[预测说明](poa_diverse/预测说明.md) · [选定模型与参数](poa_diverse/selection.json)\n\n"
        "新工况默认用 98 组全量拟合的 full。fixed 仅用于回放。使用前按实际计划确定批次。本包包含模型所需的历史工况输入与汇总标签。\n\n"
        "在本文件所在目录执行，推荐 Python 3.12。\n\n"
        "```bash\npython -m pip install -r poa_diverse/requirements-inference.txt\npython -m poa_diverse.check\npython -m poa_diverse.predict poa_diverse/examples/fixed_test.csv fixed_replay.csv --stage fixed --details\n```\n\n"
        "Linux 可在运行前执行 `sha256sum -c MANIFEST.sha256` 核验全部文件。\n"
    )
    return s.encode()


def validate(path, which):
    with ZipFile(path) as z:
        names = z.namelist()
        assert len(names) == len(set(names))
        assert all(
            not PurePosixPath(n).is_absolute()
            and ".." not in PurePosixPath(n).parts
            and "\\" not in n
            for n in names
        )
        sums = {
            name: key
            for key, name in (
                ln.split("  ", 1)
                for ln in z.read("MANIFEST.sha256").decode().splitlines()
            )
        }
        assert set(sums) == set(names) - {"MANIFEST.sha256"}
        for name, code in sums.items():
            assert sha(z.read(name)) == code, name
        assert ("blast.csv" in names) == (which == "project")
        assert len([n for n in names if n.startswith("poa_diverse/models/")]) == 84
        selection = json.loads(z.read("poa_diverse/selection.json"))
        for cfg in selection["models"].values():
            for name, code in cfg["files_sha256"].items():
                assert sums["poa_diverse/" + name] == code
        if which == "project":
            assert (
                sums[MANIFEST.relative_to(ROOT).as_posix()]
                == selection["previous_comparison_manifest_sha256"]
            )
            assert sums["blast.csv"] == selection["original_data_sha256"]
            assert len([n for n in names if n.endswith("/trace.csv")]) == 202
            assert len([n for n in names if n.endswith("/trials.csv")]) == 404
        return len(names)


def build(path, which):
    files = sources(which)
    with ZipFile(path, "w", compression=ZIP_DEFLATED, compresslevel=5) as z:
        lines = []

        def add(name, content):
            lines.append(sha(content) + "  " + name)
            z.writestr(name, content)

        add("README.md", intro(which))
        with ThreadPoolExecutor(max_workers=6) as pool:
            for i in range(0, len(files), 90):
                block = files[i : i + 90]
                for f, payload in zip(
                    block, pool.map(Path.read_bytes, block), strict=True
                ):
                    add(f.relative_to(ROOT).as_posix(), payload)
        z.writestr("MANIFEST.sha256", "\n".join(lines) + "\n")
    n = validate(path, which)
    print("Verified", path.name, n, path.stat().st_size, flush=True)


def main():
    if not __debug__:
        raise RuntimeError("Run without -O")
    DELIVERY.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=DELIVERY, prefix=".v5-") as staging:
        folder = Path(staging)
        for kind, name in ARCHIVES.items():
            build(folder / name, kind)
        (folder / SUMS).write_text(
            "".join(
                digest_file(folder / name) + "  " + name + "\n"
                for name in ARCHIVES.values()
            ),
            encoding="utf-8",
        )
        for name in (*ARCHIVES.values(), SUMS):
            (folder / name).replace(DELIVERY / name)


if __name__ == "__main__":
    main()
