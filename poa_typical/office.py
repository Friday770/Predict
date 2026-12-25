"""Use a temporary LibreOffice profile for PDF export and an independent formula recalculation."""

import shutil
import subprocess
import tempfile
from pathlib import Path

from .base import OUT
from .document import NAME
from .workbook import PATH, check


def main():
    tool = shutil.which("libreoffice") or shutil.which("soffice")
    if not tool:
        print("缺少 LibreOffice。已生成 Word 和 Excel，跳过 PDF 转换与外部公式复算。")
        return
    with tempfile.TemporaryDirectory(prefix="x50-office-") as folder:
        tmp = Path(folder)
        cmd = [
            tool,
            "-env:UserInstallation=" + (tmp / "profile").as_uri(),
            "--headless",
            "--convert-to",
        ]
        for suffix, src in [("xlsx", PATH), ("pdf", OUT / (NAME + ".docx"))]:
            subprocess.run(
                [*cmd, suffix, "--outdir", str(tmp), str(src)], check=True, timeout=180
            )
            assert (tmp / src.with_suffix("." + suffix).name).stat().st_size > 0
        check(PATH, tmp / PATH.name)
        pdf = tmp / (NAME + ".pdf")
        shutil.copy2(pdf, OUT / pdf.name)
        print("Saved", OUT / pdf.name)


if __name__ == "__main__":
    main()
