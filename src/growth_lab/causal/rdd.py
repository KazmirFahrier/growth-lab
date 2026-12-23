"""Sharp regression discontinuity with a density-continuity gate.

If units can push themselves across the threshold, the design is broken. The
density of the running variable must therefore be continuous at the cutoff
before any effect is estimated. The gate follows McCrary (2008): bin the
running variable, fit a curve to the counts on each side, and compare the two
fitted heights at the cutoff. The counts themselves may slope, because a
density that rises or falls smoothly is not evidence of manipulation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from growth_lab.causal._regression import FloatArray, add_intercept, normal_two_sided_p, ols
from growth_lab.causal.exceptions import AssumptionViolation

DENSITY_BINS_PER_SIDE = 20


def _height_at_cutoff(centers: FloatArray, counts: FloatArray) -> tuple[float, float]:
    """Expected count per bin at the cutoff and its variance, from a weighted
    quadratic fit to one side. Counts are Poisson, so variance = mean."""
    scaled = centers / float(np.max(np.abs(centers)))
    design = np.column_stack([np.ones(len(scaled)), scaled, scaled**2])
    smooth = np.maximum(counts - ols(design, counts).residuals, 1.0)
    root = 1.0 / np.sqrt(smooth)
    weighted = design * root[:, None]
    covariance = np.linalg.inv(weighted.T @ weighted)
    beta = covariance @ (weighted.T @ (counts * root))
    return float(beta[0]), float(covariance[0, 0])


def density_discontinuity(centered: FloatArray, bandwidth: float) -> tuple[float, float, float]:
    """Fitted counts just below and just above the cutoff, and the p-value of
    the hypothesis that they are equal."""
    edges = np.linspace(0.0, bandwidth, DENSITY_BINS_PER_SIDE + 1)
    centers = (edges[:-1] + edges[1:]) / 2.0
    above = np.histogram(centered[centered >= 0], bins=edges)[0].astype(np.float64)
    # mirrored, so that a value of exactly zero belongs to the upper side only
    below = np.histogram(-centered[centered < 0], bins=edges)[0].astype(np.float64)
    if above.sum() < 100 or below.sum() < 100:
        raise ValueError("too few observations near the cutoff for a density check")
    height_below, var_below = _height_at_cutoff(centers, below)
    height_above, var_above = _height_at_cutoff(centers, above)
    z = (height_above - height_below) / math.sqrt(var_above + var_below)
    return height_below, height_above, normal_two_sided_p(z)


@dataclass(frozen=True)
class RddResult:
    effect: float
    se: float
    bandwidth: float
    n_left: int
    n_right: int
    density_p_value: float


def sharp_rdd(
    running: FloatArray,
    outcome: FloatArray,
    cutoff: float,
    bandwidth: float | None = None,
    density_alpha: float = 0.001,
) -> RddResult:
    """Local-linear sharp RDD: separate fits each side, effect at the cutoff."""
    if len(running) != len(outcome):
        raise ValueError("running and outcome must be the same length")
    h = 0.5 * float(np.std(running)) if bandwidth is None else bandwidth
    if h <= 0:
        raise ValueError(f"bandwidth must be positive: {h}")

    centered = running - cutoff

    height_below, height_above, density_p = density_discontinuity(centered, h)
    if density_p < density_alpha:
        raise AssumptionViolation(
            f"density discontinuity at the cutoff (fitted count per bin "
            f"{height_below:.0f} just below vs {height_above:.0f} just above, "
            f"p={density_p:.2e}): units appear to sort across the threshold; "
            "RDD is not identified"
        )

    left = (centered < 0) & (centered >= -h)
    right = (centered >= 0) & (centered <= h)
    if left.sum() < 10 or right.sum() < 10:
        raise ValueError("too few observations within the bandwidth")

    fit_left = ols(add_intercept(centered[left]), outcome[left])
    fit_right = ols(add_intercept(centered[right]), outcome[right])
    effect = float(fit_right.beta[0] - fit_left.beta[0])
    se = math.sqrt(float(fit_right.se[0]) ** 2 + float(fit_left.se[0]) ** 2)
    return RddResult(
        effect=effect,
        se=se,
        bandwidth=h,
        n_left=int(left.sum()),
        n_right=int(right.sum()),
        density_p_value=density_p,
    )
