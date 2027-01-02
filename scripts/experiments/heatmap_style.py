"""Blue-red colour scales shared by the paper heatmaps; the light grey midpoint marks the reference value of each figure."""

import numpy as np
from matplotlib.colors import FuncNorm, TwoSlopeNorm

LOSS_CMAP = "coolwarm"  # low loss blue, high loss red
GAIN_CMAP = "coolwarm_r"  # gain below the floor red, above blue


def log_norm(low, center, high):
    """Logarithmic scale with `center` in the middle (light grey) of the colour map."""
    xs, ys = np.log10([low, center, high]), [0.0, 0.5, 1.0]
    return FuncNorm(
        (lambda v: np.interp(np.log10(np.clip(v, low, high)), xs, ys), lambda u: 10 ** np.interp(u, ys, xs)),
        vmin=low,
        vmax=high,
    )


# overfit tests: grey at the 0.5 nat memorization threshold
OVERFIT_SCALE, OVERFIT_TICKS = (0.01, 0.5, 8.0), [0.01, 0.03, 0.1, 0.5, 1, 2, 4, 8]
# patch sweep: grey at ln 290, a uniform prediction
STRIDE_SCALE, STRIDE_TICKS = (1.0, 5.67, 11.0), [1, 2, 3, 4, 5.67, 8, 11]


def gain_norm(low, high):
    """Signed gain (no logarithm possible): grey at 0, the unigram floor."""
    return TwoSlopeNorm(0.0, low, high)
