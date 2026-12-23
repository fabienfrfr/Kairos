"""Shared matplotlib style of the paper figures."""

RUN_LABELS = {"pilot-diffusion": "diffusion only", "pilot-mae-transition-diffusion": "curriculum"}
COLORS = ("#0072B2", "#D55E00", "#009E73", "#CC79A7")
RC = {
    "pdf.fonttype": 42,
    "font.size": 7.5,
    "axes.titlesize": 8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.2,
    "lines.linewidth": 1.3,
    "legend.frameon": False,
}


def run_label(name: str) -> str:
    """Readable legend label of a pilot run, or its folder name."""
    return RUN_LABELS.get(name, name)
