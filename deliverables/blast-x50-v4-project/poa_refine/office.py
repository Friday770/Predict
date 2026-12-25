"""Export the local report, independently recalculate formula cells, and check links."""

import argparse
import re
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET
from zipfile import ZipFile

from .base import OUT
from .display import BOOK, NAME


def inspect(path):
    """Check every internal link and formula, including those from a streamed sheet."""
    ns = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    refs = {}
    with ZipFile(path) as z:
        tabs = [
            a.attrib["name"]
            for a in ET.fromstring(z.read("xl/workbook.xml")).iter(ns + "sheet")
        ]
        for i, key in enumerate(tabs, 1):
            page = ET.fromstring(z.read(f"xl/worksheets/sheet{i}.xml"))
            links = [
                h.attrib["location"].rsplit("!", 1)[0].strip("'")
                for h in page.iter(ns + "hyperlink")
            ]
            if i == 1:
                assert len(links) == len(tabs) - 1 and set(links) == set(tabs[1:]), (
                    links,
                    tabs,
                )
            else:
                assert links == [tabs[0]], (key, links)
            fields = [p.text for p in page.iter(ns + "f")]
            assert not any("#REF!" in v for v in fields)
            refs[key] = len(fields)
    print("Verified workbook navigation and formulas", len(tabs), sum(refs.values()))
    return sum(refs.values())


def pdfcheck(path):
    if shutil.which("pdfinfo"):
        info = subprocess.run(
            ["pdfinfo", str(path)], check=True, text=True, capture_output=True
        ).stdout
        pages = int(re.search(r"Pages:\s+(\d+)", info).group(1))
        print("Pages", pages)
        if pages != 10:
            raise ValueError(f"Recheck pagination of {path} ({pages} pages)")
    if shutil.which("pdftotext"):
        pages = (
            subprocess.run(
                ["pdftotext", "-layout", str(path), "-"],
                capture_output=True,
                check=True,
            )
            .stdout.decode()
            .split("\f")
        )
        content = [p for p in pages if p.strip()]
        assert len(content) == 10
        for i, pg in enumerate(content, 1):
            assert f"{i:02d}" in pg and re.search(rf"图\s*{i}\b", pg), (i, pg[:130])
            assert not re.search(r"#REF!|#VALUE!|nan\b|#DIV/0!|\ufffd", pg)
        print("Checked ten text sections, figures, and captions")


def export(tool, tmp, source, fmt):
    command = [
        tool,
        "-env:UserInstallation=" + (tmp / "profile").as_uri(),
        "--headless",
        "--convert-to",
        fmt,
        "--outdir",
        str(tmp),
        str(source),
    ]
    subprocess.run(command, check=True, timeout=600)
    target = tmp / source.with_suffix("." + fmt).name
    assert target.is_file() and target.stat().st_size > 0
    return target


def run(xlsx, docx, save=True):
    tool = shutil.which("libreoffice") or shutil.which("soffice")
    if not tool:
        raise FileNotFoundError("PDF 排版与 XLSX 外部复算需要 LibreOffice。")
    with TemporaryDirectory(prefix="blast-x50-v4-") as root:
        tmp = Path(root)
        if docx:
            copy = export(tool, tmp, docx, "pdf")
            path = docx.with_suffix(".pdf")
            stage = path.with_suffix(".pending.pdf")
            shutil.copy2(copy, stage)
            print("PDF preview", stage)
            pdfcheck(stage)
            stage.replace(path)
            print("Saved", path)
        if xlsx:
            n = inspect(xlsx)
            recalc = export(tool, tmp, xlsx, "xlsx")
            from .workbook import check

            result = check(recalc, save=save)
            assert result["formulas_checked"] == n


if __name__ == "__main__":
    c = argparse.ArgumentParser()
    only = c.add_mutually_exclusive_group()
    only.add_argument("--pdf-only", action="store_true")
    only.add_argument("--excel-only", action="store_true")
    c.add_argument("--book", type=Path, default=BOOK)
    c.add_argument("--document", type=Path, default=OUT / (NAME + ".docx"))
    o = c.parse_args()
    run(
        None if o.pdf_only else o.book,
        None if o.excel_only else o.document,
        save=o.book.resolve() == BOOK.resolve(),
    )
