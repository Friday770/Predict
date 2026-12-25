"""Cross-check output tables, documents, formula cells and raw training records."""

import hashlib
import json
import re
import shutil
import subprocess
import sys
from argparse import ArgumentParser
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pandas as pd
from docx import Document
from openpyxl import load_workbook
from PIL import Image

from poa_refine.office import export, inspect
from poa_typical.base import digest

from .common import ABLATE, ALL, COMPARE, HERE, NEW, OUT, PRIOR, V3, point_path
from .display import BOOK, FIG, MODELS, NAME, POINTS, f, interval, pc, point, read
from .paper_tables import NAME as SHORT_NAME
from .score_interval import SCORES
from .score_point import view
from .workbook import PREDICTIONS

DOCS = [(NAME, "对比实验报告.md", 9, 8), (SHORT_NAME, "论文对比表.md", 2, 0)]
SUMMARY = OUT / "verification.json"
ARCHIVE = HERE / "X50对比实验成果.zip"


def pdf_text(path, expected):
    pages = (
        subprocess.run(
            ["pdftotext", "-layout", str(path), "-"], check=True, capture_output=True
        )
        .stdout.decode()
        .split("\f")
    )
    pages = [s for s in pages if s.strip()]
    assert len(pages) == expected, (path, len(pages))
    for text in pages:
        assert not re.search(
            r"#REF!|#VALUE!|\bnan\b|#DIV/0!|\ufffd", text, re.IGNORECASE
        )
    return pages


def reports(render=False):
    stats = {}
    with TemporaryDirectory(prefix="x50-preview-") as root:
        for title, md, n, images in DOCS:
            pdf = OUT / (title + ".pdf")
            doc = OUT / (title + ".docx")
            if render:
                tmp = export(shutil.which("libreoffice"), Path(root), doc, "pdf")
                pdf_text(tmp, n)
                shutil.copy2(tmp, pdf)
            text = (HERE / md).read_text(encoding="utf8")
            word = Document(doc)
            assert len(word.inline_shapes) == images
            lines = [
                s
                for s in text.splitlines()
                if s.startswith("|") and not s.startswith("| ---")
            ]
            actual = []
            for table in word.tables:
                for r in table.rows:
                    actual.append(
                        "| "
                        + " | ".join(c.text.replace("|", " / ") for c in r.cells)
                        + " |"
                    )
            assert lines == actual, md
            pages = pdf_text(pdf, n)
            if images:
                for j, p in enumerate(pages, 1):
                    assert re.search(rf"\b{j:02}\s+", p)
                    if j <= 8:
                        assert re.search(rf"图\s*{j}\b", p)
            else:
                assert re.search(r"表\s*3\s+", pages[0])
                for j in (4, 5, 6):
                    assert re.search(rf"表\s*{j}\s+", pages[1])
            for m in POINTS:
                v = point(m)
                for value in (f(v.rmse), f(v.mae), f(v.r2, 4)):
                    assert value in text and value in pages[0], (title, value)
            a = interval("batch")
            for value in (pc(a.picp80), f(a.mpiw80), f(a.wis)):
                assert value in text and value in "".join(pages)
            stats[title] = {
                "pages": n,
                "tables": len(word.tables),
                "table_rows": len(actual),
                "embedded_figures": images,
            }
    for md in HERE.glob("*.md"):
        for dest in re.findall(r"\]\(([^)]+)\)", md.read_text()):
            if dest.startswith(("http", "#")):
                continue
            assert (HERE / dest.split("#")[0]).exists(), (md, dest)
    fig_paths = sorted(FIG.glob("[0-9][0-9]-*.png"))
    assert len(fig_paths) == 8
    for path in fig_paths:
        with Image.open(path) as image:
            assert image.width > 2000 and image.height > 800
            image.verify()
        pdf_text(path.with_suffix(".pdf"), 1)
    pdf_text(FIG / "X50对比实验图集.pdf", 8)
    return stats


def check_calculation(file):
    w = load_workbook(file, read_only=True, data_only=True)
    a = w["公式复算"]
    rows = list(a.iter_rows(min_row=4, values_only=True))
    assert len(rows) == len(PREDICTIONS)
    largest = 0.0
    for m, values in zip(PREDICTIONS, rows, strict=True):
        v = point(m)
        assert values[0] == MODELS[m]
        expected = np.asarray([v.rmse, v.mae, v.r2])
        for j in (2, 5):
            x = np.array(values[j : j + 3], dtype=float)
            largest = max(largest, abs(x - expected).max())
            np.testing.assert_allclose(x, expected, rtol=0, atol=1e-12)
        assert 0 <= values[8] < 1e-12
    w.close()
    return float(largest)


def workbook():
    n = inspect(BOOK)
    assert n == len(PREDICTIONS) * 4
    wb = load_workbook(BOOK, data_only=True, read_only=True)
    assert len(wb.sheetnames) == 32
    expected = {
        "折外3920条": 3920,
        "批量版区间明细": 8320,
        "原始110条": 110,
        "固定98条": 98,
        "点指标全表": 864,
        "区间指标全表": 96,
        "点模型选参": 2010,
        "区间选参": 1608,
        "优化器对比": 232,
        "公式复算": len(PREDICTIONS),
    }
    for name, count in expected.items():
        assert wb[name].max_row == 3 + count, (name, wb[name].max_row, count)
    rows = 0
    for page in wb.worksheets:
        for i, values in enumerate(page.iter_rows()):
            if i < 3:
                continue
            for cell in values:
                assert cell.data_type != "e", (page.title, cell.coordinate, cell.value)
            if page.title != "目录":
                rows += 1
    for k in ["表3点预测", "表4覆盖率", "表5区间对比", "表6区间消融"]:
        for line in wb[k].iter_rows(min_row=4, values_only=True):
            assert all(isinstance(v, (int, float)) for v in line[3:7]), (k, line)
    actual = list(wb["表3点预测"].iter_rows(min_row=4, values_only=True))
    for row, m in zip(actual, POINTS):
        assert row[0] == MODELS[m]
        checks = [
            point(m, "fixed", role="train"),
            point(m, "fixed"),
            point(m),
            point(m, target="event"),
        ]
        np.testing.assert_allclose(
            row[1:],
            [u for v in checks for u in (v.rmse, v.mae, v.r2)],
            rtol=0,
            atol=1.0e-14,
        )
    wb.close()
    err = check_calculation(BOOK)
    with TemporaryDirectory(prefix="x50-calc-") as root:
        office = export(shutil.which("libreoffice"), Path(root), BOOK, "xlsx")
        err = max(err, check_calculation(office))
    return {
        "sheets": 32,
        "rows": rows,
        "recalculated_formulas": n,
        "max_absolute_error": err,
    }


def match_subsets():
    shared = {}

    def check(a, b, keys, fields):
        ar = read(a)
        br = read(b)
        both = ar.merge(br, on=keys, validate="one_to_one")
        assert len(ar) == len(both) > 0, (a, b)
        for k in fields:
            np.testing.assert_allclose(
                both[k + "_x"], both[k + "_y"], rtol=0, atol=2e-12
            )
        shared[a] = len(ar)

    for k in ("point", "interval"):
        cols = ["scope", "target", "role", "method"]
        fields = (
            ["rmse", "mae", "r2", "N"]
            if k == "point"
            else ["picp80", "mpiw80", "wis", "crps", "brier", "N"]
        )
        check("first_" + k + "_metrics", k + "_metrics", cols, fields)
        if (SCORES / ("partial_" + k + "_paired.csv")).exists():
            check(
                "partial_" + k + "_paired",
                k + "_paired",
                ["scope", "unit", "target", "metric", "method", "control"],
                ["delta", "draws", "p025", "median", "p975"],
            )
    keys = ["scope", "target", "role", "method"]
    if (SCORES / "point_ablation_metrics.csv").exists():
        check(
            "point_ablation_metrics", "point_metrics", keys, ["rmse", "mae", "r2", "N"]
        )
    if (SCORES / "ablation_metrics.csv").exists():
        check(
            "ablation_metrics",
            "interval_metrics",
            keys,
            ["picp80", "mpiw80", "wis", "crps", "brier", "N"],
        )
    if (SCORES / "fixed_optimizer_metrics.csv").exists():
        check(
            "fixed_optimizer_metrics",
            "optimizer_metrics",
            ["scope", "target", "budget", "model", "method"],
            ["rmse", "mae", "r2", "gap_mm", "optimal_rate"],
        )
    # The paired statistics must equal score differences for every comparison.
    for k in ("point", "interval"):
        loss = read(k + "_metrics")
        vals = loss[loss.role.eq("test")].copy()
        if k == "interval":
            vals["absolute_calibration_error80"] = abs(vals.picp80 - 0.8)
        vals = vals.set_index(["scope", "target", "method"])
        data = read(k + "_paired")
        for metric, df in data.groupby("metric"):
            a = df[["scope", "target", "method"]]
            b = df[["scope", "target", "control"]]
            x = vals[metric].reindex(pd.MultiIndex.from_frame(a)).to_numpy()
            y = vals[metric].reindex(pd.MultiIndex.from_frame(b)).to_numpy()
            np.testing.assert_allclose(df.delta, x - y, rtol=0, atol=2e-12)
        assert (data.p025 <= data["median"]).all() and (
            data["median"] <= data.p975
        ).all()
    return shared


def evidence():
    assert digest(V3 / "observations.csv") == digest(SCORES / "observations.csv")
    for line in (OUT / "design.sha256").read_text().splitlines():
        expected, name = line.split(maxsplit=1)
        assert digest(HERE.parent / name) == expected
    raw = pd.read_csv(HERE.parent / "blast.csv")
    obs = read("observations")
    pd.testing.assert_frame_equal(raw, obs[raw.columns])
    p = read("point_audit")
    q = read("interval_audit")
    assert len(p) == 2010 and len(q) == 1206
    for k, z in (("point", p), ("interval", q)):
        assert set(z.task) == set(ALL) and not z.duplicated(["method", "task"]).any(), k
    assert len(view("all")) == 48
    assert all(
        len(list((OUT / "point" / m).glob("*/best.json"))) == 185
        for m in COMPARE + ABLATE
    )
    bp = p[(p.method == "bp") & p.task.isin(NEW)]
    assert bp.bp_replay.max() <= 1.0e-7 and bp.refit_control.max() <= 1.0e-7
    originals = read("point_parameters")
    assert len(originals) == len(p)
    for key in ALL:
        for m in ("poa", "batch", *COMPARE, *ABLATE):
            src = point_path(key, m)
            a = json.loads((src / "best.json").read_text(encoding="utf-8"))
            assert digest(src / "trace.csv") == a["trace_sha256"]
    legacy = read("rf_sensitivity").set_index("scope")
    np.testing.assert_allclose(
        legacy.loc["all40", "original_rmse"], point("rf").rmse, atol=2e-12, rtol=0
    )
    resp = json.loads((SCORES / "resample.json").read_text())
    assert resp["draws"] == 50000
    assert len(list((OUT / "optimizer").glob("*/*/*.npz"))) == 2 * len(PRIOR) * 12
    return {
        "observations": len(obs),
        "conditions": obs.group.nunique(),
        "point_analyses": len(p),
        "point_queries": int(p.budget.sum()),
        "interval_analyses": len(q),
        "interval_queries": int(q.budget.sum()),
        "bp_gpu_new": int(bp.device.eq("cuda").sum()),
        "bp_cpu_new": int(bp.device.eq("cpu").sum()),
        "optimizations": 2688,
        "paired_draws": resp["draws"],
    }


def bundle():
    assets = [
        *HERE.glob("*.py"),
        *HERE.glob("*.md"),
        HERE / "run.sh",
        *OUT.glob("X50*.*"),
        SUMMARY,
        OUT / "design.sha256",
        *FIG.glob("[0-9][0-9]-*.png"),
        *FIG.glob("[0-9][0-9]-*.pdf"),
        FIG / "X50对比实验图集.pdf",
        *[
            p
            for p in SCORES.glob("*")
            if p.is_file()
            and not p.name.startswith(
                ("partial_", "point_ablation_", "ablation_", "fixed_optimizer_")
            )
        ],
    ]
    for meta in [
        OUT / "point/bp/device.json",
        *list((OUT / "point/bp").glob("*/gpu_recheck.json")),
    ]:
        if meta.exists():
            assets.append(meta)
    extra = {
        "blast.csv": HERE.parent / "blast.csv",
        "search_spaces.json": V3 / "point/comparison.json",
    }
    assert len(assets) == len(set(assets))
    targets = {str(p.relative_to(HERE)): p for p in assets} | extra
    text = "".join(
        f"{digest(file)}  {name}\n" for name, file in sorted(targets.items())
    )
    (OUT / "delivery.sha256").write_text(text, encoding="utf8")
    with ZipFile(ARCHIVE, "w", compression=ZIP_DEFLATED, compresslevel=5) as fz:
        for name, file in sorted(targets.items()):
            fz.write(file, "comparison_v4/" + name)
        fz.writestr("comparison_v4/delivery.sha256", text)
    with ZipFile(ARCHIVE) as fz, TemporaryDirectory(prefix="x50-pack-") as root:
        assert fz.testzip() is None and len(fz.namelist()) == len(targets) + 1
        for name, file in targets.items():
            assert hashlib.sha256(
                fz.read("comparison_v4/" + name)
            ).hexdigest() == digest(file)
        fz.extractall(root)
        subprocess.run(
            [sys.executable, "-I", "recheck_scores.py"],
            check=True,
            cwd=Path(root) / "comparison_v4",
            timeout=240,
        )
    print(
        "Verified archive",
        ARCHIVE.name,
        len(targets) + 1,
        "files",
        ARCHIVE.stat().st_size,
        "bytes",
    )


def main():
    parser = ArgumentParser()
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--package", action="store_true")
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Use Python with assertions enabled.")
    subprocess.run(
        [sys.executable, str(HERE / "recheck_scores.py")], check=True, timeout=240
    )
    result = {
        "source": evidence(),
        "matched_subsets": match_subsets(),
        "reports": reports(args.render),
        "workbook": workbook(),
    }
    report = json.dumps(result, ensure_ascii=False, indent=2)
    SUMMARY.write_text(report + "\n", encoding="utf8")
    print(report, flush=True)
    if args.package:
        bundle()


if __name__ == "__main__":
    main()
