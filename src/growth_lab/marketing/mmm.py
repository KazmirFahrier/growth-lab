"""Media mix model: geometric adstock + saturation, fit from first principles.

Conditional on each channel's nonlinear parameters (adstock decay, half-
saturation point) the model is linear, so fitting alternates between a
per-channel grid search over the nonlinear pair and an exact OLS solve for
the linear part (base, day-of-week, channel betas). Uncertainty comes from a
moving-block residual bootstrap that respects the serial structure and
repeats the whole fit, shape search included, in every round.

Every claim is scored against simulator truth in tests/test_marketing_recovery.py.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from growth_lab.causal._regression import ols

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]

DECAY_GRID: tuple[float, ...] = tuple(round(0.05 * k, 2) for k in range(19))  # 0.00..0.90
# Seventeen steps from a quarter to four times the median, evenly spaced in logs.
# A coarser grid adds an error of its own that no interval accounts for.
HALF_SAT_MULTIPLIERS: tuple[float, ...] = tuple(round(2.0 ** (k / 4), 4) for k in range(-8, 9))


def adstock(spend: FloatArray, decay: float) -> FloatArray:
    """Geometric carryover: a_t = spend_t + decay * a_{t-1}."""
    if not 0.0 <= decay < 1.0:
        raise ValueError(f"decay out of [0, 1): {decay}")
    out = np.empty_like(spend)
    carry = 0.0
    for t in range(len(spend)):
        carry = spend[t] + decay * carry
        out[t] = carry
    return out


def saturate(adstocked: FloatArray, half_sat: float) -> FloatArray:
    """Michaelis-Menten saturation, 0..1 with value 0.5 at `half_sat`."""
    if half_sat <= 0:
        raise ValueError(f"half_sat must be positive: {half_sat}")
    result: FloatArray = adstocked / (adstocked + half_sat)
    return result


@dataclass(frozen=True)
class MmmFit:
    channels: tuple[str, ...]
    beta: FloatArray
    decay: FloatArray
    half_sat: FloatArray
    base: float
    dow_effect: FloatArray  # 7 entries, Monday first, Monday pinned to 0
    fitted: FloatArray
    r_squared: float
    contribution: FloatArray  # (n_days, n_channels)

    def roas(self, spend: FloatArray) -> FloatArray:
        """Incremental revenue per unit spend over the fitted window."""
        result: FloatArray = self.contribution.sum(axis=0) / spend.sum(axis=0)
        return result


@dataclass(frozen=True)
class MmmDraws:
    """Refitted curves from the bootstrap, one row per round."""

    beta: FloatArray  # (n_boot, n_channels)
    decay: FloatArray
    half_sat: FloatArray
    roas: FloatArray


@dataclass(frozen=True)
class _Candidates:
    """Every (decay, half_sat) curve of one channel, evaluated once."""

    decay: FloatArray
    half_sat: FloatArray
    curves: FloatArray  # (n_days, n_candidates)


def _candidate_curves(spend: FloatArray) -> _Candidates:
    decays, half_sats, curves = [], [], []
    for d in DECAY_GRID:
        adstocked = adstock(spend, d)
        median = max(float(np.median(adstocked)), 1e-9)
        for mult in HALF_SAT_MULTIPLIERS:
            decays.append(d)
            half_sats.append(mult * median)
            curves.append(saturate(adstocked, mult * median))
    return _Candidates(np.array(decays), np.array(half_sats), np.column_stack(curves))


def _calendar(day_of_week: IntArray) -> FloatArray:
    """Intercept plus six weekday dummies (Monday is the reference)."""
    dummies = [(day_of_week == d).astype(np.float64) for d in range(1, 7)]
    return np.column_stack([np.ones(len(day_of_week)), *dummies])


def _search_shapes(
    revenue: FloatArray,
    calendar: FloatArray,
    candidates: list[_Candidates],
    start: IntArray,
    n_rounds: int,
) -> IntArray:
    """Coordinate descent over the shape grid; returns one index per channel.

    With the other channels fixed, the error of adding a curve x to the
    regression is |y|^2 - (x.y)^2 / |x|^2 once x and y have been residualized
    on everything else, so all candidates of a channel are scored together.
    """
    chosen = start.copy()
    n_ch = len(candidates)
    best = np.inf
    for _ in range(n_rounds):
        improved = False
        for c in range(n_ch):
            others = [candidates[k].curves[:, chosen[k]] for k in range(n_ch) if k != c]
            q, _r = np.linalg.qr(np.column_stack([calendar, *others]))
            y = revenue - q @ (q.T @ revenue)
            x = candidates[c].curves
            x = x - q @ (q.T @ x)
            norms = np.maximum((x * x).sum(axis=0), 1e-12)
            sse = float(y @ y) - (x.T @ y) ** 2 / norms
            index = int(np.argmin(sse))
            if sse[index] < best - 1e-6:
                best = float(sse[index])
                improved = improved or index != chosen[c]
                chosen[c] = index
        if not improved:
            break
    return chosen


def _start_shapes() -> int:
    """Grid index of 'no carryover, half-saturation at the median spend'."""
    return DECAY_GRID.index(0.0) * len(HALF_SAT_MULTIPLIERS) + HALF_SAT_MULTIPLIERS.index(1.0)


def fit_mmm(
    spend: FloatArray,
    revenue: FloatArray,
    day_of_week: IntArray,
    channels: tuple[str, ...],
    n_rounds: int = 3,
) -> MmmFit:
    """Coordinate descent: grid-search each channel's (decay, half_sat) with
    all others fixed, solving the linear part exactly at every candidate."""
    n_days, n_ch = spend.shape
    if len(revenue) != n_days or len(day_of_week) != n_days or len(channels) != n_ch:
        raise ValueError("inconsistent shapes")

    calendar = _calendar(day_of_week)
    candidates = [_candidate_curves(spend[:, c]) for c in range(n_ch)]
    start = np.full(n_ch, _start_shapes(), dtype=np.int64)
    chosen = _search_shapes(revenue, calendar, candidates, start, n_rounds)
    decay = np.array([candidates[c].decay[chosen[c]] for c in range(n_ch)])
    half_sat = np.array([candidates[c].half_sat[chosen[c]] for c in range(n_ch)])
    curves = np.column_stack([candidates[c].curves[:, chosen[c]] for c in range(n_ch)])

    final = ols(np.column_stack([calendar, curves]), revenue)
    beta = final.beta[7:].astype(np.float64)
    if np.any(beta < 0):
        raise RuntimeError(
            f"MMM produced negative channel effects {beta.round(1).tolist()}: "
            "the model is misspecified for this data, refusing to report"
        )
    contribution: FloatArray = curves * beta
    fitted = revenue - final.residuals
    total_ss = float(((revenue - revenue.mean()) ** 2).sum())
    r_squared = 1.0 - float(final.residuals @ final.residuals) / total_ss
    return MmmFit(
        channels=channels,
        beta=beta,
        decay=decay,
        half_sat=half_sat,
        base=float(final.beta[0]),
        dow_effect=np.concatenate(([0.0], final.beta[1:7])),
        fitted=fitted,
        r_squared=r_squared,
        contribution=contribution,
    )


def bootstrap_mmm(
    fit: MmmFit,
    spend: FloatArray,
    revenue: FloatArray,
    day_of_week: IntArray,
    n_boot: int = 200,
    block_days: int = 14,
    seed: int = 0,
    refit_shapes: bool = True,
    n_rounds: int = 3,
) -> MmmDraws:
    """Moving-block residual bootstrap of the whole fit.

    Each round adds resampled 14-day blocks of residuals to the fitted
    revenue and repeats the shape search, so the draws carry the uncertainty
    about carryover and saturation as well as about the channel effects.
    `refit_shapes=False` holds the curves at their fitted shape. That is the
    common shortcut, and it gives intervals that are too narrow.
    """
    rng = np.random.default_rng(seed)
    n_days, n_ch = spend.shape
    if n_days < block_days:
        raise ValueError(f"need at least {block_days} days for one block")
    calendar = _calendar(day_of_week)
    candidates = [_candidate_curves(spend[:, c]) for c in range(n_ch)]
    fitted_shape = np.array(
        [
            int(
                np.argmin(
                    np.abs(candidates[c].decay - fit.decay[c]) * 1e9
                    + np.abs(candidates[c].half_sat - fit.half_sat[c])
                )
            )
            for c in range(n_ch)
        ],
        dtype=np.int64,
    )
    n_parameters = 7 + 3 * n_ch  # calendar plus beta, decay and half_sat per channel
    residuals = (revenue - fit.fitted) * math.sqrt(n_days / max(n_days - n_parameters, 1))
    n_blocks = math.ceil(n_days / block_days)

    beta = np.empty((n_boot, n_ch))
    decay = np.empty((n_boot, n_ch))
    half_sat = np.empty((n_boot, n_ch))
    roas = np.empty((n_boot, n_ch))
    total_spend = spend.sum(axis=0)
    for b in range(n_boot):
        starts = rng.integers(0, n_days - block_days + 1, size=n_blocks)
        resampled = np.concatenate([residuals[s : s + block_days] for s in starts])[:n_days]
        y_star = fit.fitted + resampled
        chosen = fitted_shape
        if refit_shapes:
            chosen = _search_shapes(y_star, calendar, candidates, fitted_shape, n_rounds)
        curves = np.column_stack([candidates[c].curves[:, chosen[c]] for c in range(n_ch)])
        beta[b] = ols(np.column_stack([calendar, curves]), y_star).beta[7:]
        decay[b] = [candidates[c].decay[chosen[c]] for c in range(n_ch)]
        half_sat[b] = [candidates[c].half_sat[chosen[c]] for c in range(n_ch)]
        roas[b] = curves.sum(axis=0) * beta[b] / total_spend
    return MmmDraws(beta=beta, decay=decay, half_sat=half_sat, roas=roas)


def bootstrap_roas_ci(
    fit: MmmFit,
    spend: FloatArray,
    revenue: FloatArray,
    day_of_week: IntArray,
    n_boot: int = 200,
    block_days: int = 14,
    level: float = 0.95,
    seed: int = 0,
    refit_shapes: bool = True,
) -> tuple[FloatArray, FloatArray]:
    """Percentile interval for each channel's return on spend."""
    draws = bootstrap_mmm(fit, spend, revenue, day_of_week, n_boot, block_days, seed, refit_shapes)
    lo = (1.0 - level) / 2.0
    lower: FloatArray = np.quantile(draws.roas, lo, axis=0)
    upper: FloatArray = np.quantile(draws.roas, 1.0 - lo, axis=0)
    return lower, upper
