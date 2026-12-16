"""Plain-text abstract of the paper for arXiv, derived from the LaTeX abstract so the two cannot drift apart."""

from __future__ import annotations

import re
from pathlib import Path

PAPER = Path(__file__).parents[1] / "docs" / "paper"
LINKS = "Code is available at https://github.com/fabienfrfr/Kairos . Python package at https://pypi.org/project/kairos-fm/ ."


def abstract_text(tex: str) -> str:
    """The abstract environment as one paragraph: section labels dropped, line breaks flattened; math is kept as LaTeX."""
    body = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", tex, re.DOTALL).group(1)
    body = re.sub(r"\\textbf\{[A-Za-z ]+:\}\s*", "", body)
    return re.sub(r"\s+", " ", body).strip()


def main() -> None:
    text = abstract_text((PAPER / "kairos_paper.tex").read_text())
    (PAPER / "arxiv_abstract.md").write_text(f"{text} {LINKS}\n")


if __name__ == "__main__":
    main()
