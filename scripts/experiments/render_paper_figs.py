"""Render every figure PDF included in the paper into a sibling PNG, so the French translation (kairos_paper_fr.md) can embed images. Needs poppler (`pdftoppm`); single-page figures only, which is all the paper has."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

PAPER = Path(__file__).parents[2] / "docs" / "paper"


def figure_pdfs() -> list[Path]:
    """Every \\includegraphics target of the paper, deduplicated in order."""
    tex = (PAPER / "kairos_paper.tex").read_text(encoding="utf-8")
    names = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+\.pdf)\}", tex)
    return [PAPER / name for name in dict.fromkeys(names)]


def main() -> None:
    for pdf in figure_pdfs():
        png = pdf.with_suffix(".png")
        if png.exists() and png.stat().st_mtime >= pdf.stat().st_mtime:
            print(f"up to date: {pdf.name}")
            continue
        subprocess.run(["pdftoppm", "-png", "-r", "150", "-singlefile", str(pdf), str(png.with_suffix(""))], check=True)
        print(f"rendered: {pdf.name} -> {png.name}")


if __name__ == "__main__":
    main()
