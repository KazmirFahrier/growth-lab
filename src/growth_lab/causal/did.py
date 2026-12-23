"""Difference-in-differences with a mandatory parallel-trends placebo.

The placebo runs first: a DiD on the two halves of the *pre* period, where
the true effect is zero by construction. If it "finds" an effect, the trends
are not parallel and the estimator refuses to run.

Passing the placebo is weak evidence. A hidden trend that biases the result by
7.5% passes it about two times in three. So every result also reports how
steep a hidden trend would have to be to overturn it, next to how steep a
trend the pre period can rule out, and `event_study` shows the gap between the
groups window by window.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from growth_lab.causal.exceptions import AssumptionViolation
from growth_lab.experiments.analysis import TestResult, welch_test


@dataclass(frozen=True)
class DidResult:
    att: float
    ci_low: float
    ci_high: float
    p_value: float
    placebo_p_value: float
    n_treated_units: int
    n_control_units: int
    # Differential trend (treated minus control, outcome per time step).
    pretrend_slope: float
    pretrend_slope_low: float
    pretrend_slope_high: float
    # Constant hidden trend that would move the nearer interval end to zero.
    # Zero when the interval already contains zero.
    breakdown_slope: float

    @property
    def robust_to_pretrend(self) -> bool:
        """True when even the steepest trend that the pre period allows, going
        in the direction of the effect, could not explain the result away."""
        worst = self.pretrend_slope_high if self.att > 0 else -self.pretrend_slope_low
        return self.breakdown_slope > max(worst, 0.0)


def _unit_delta_test(
    before: pd.DataFrame,
    after: pd.DataFrame,
    treated_by_unit: pd.Series,
    unit_col: str,
    outcome_col: str,
) -> TestResult:
    """Welch test on per-unit (after - before) changes, treated vs control.

    Aggregating to unit-level deltas clusters correctly by unit.
    """
    mean_before = before.groupby(unit_col)[outcome_col].mean()
    mean_after = after.groupby(unit_col)[outcome_col].mean()
    delta = (mean_after - mean_before).dropna()
    if len(delta) < 4:
        raise ValueError("too few units with both periods observed")
    is_treated = treated_by_unit.reindex(delta.index).astype(bool)
    return welch_test(
        delta[~is_treated].to_numpy(dtype=float),
        delta[is_treated].to_numpy(dtype=float),
    )


def _pretrend_slope(
    pre: pd.DataFrame,
    treated_by_unit: pd.Series,
    unit_col: str,
    time_col: str,
    outcome_col: str,
) -> TestResult:
    """Welch test on each unit's own linear slope before treatment."""
    wide = pre.pivot_table(index=unit_col, columns=time_col, values=outcome_col).dropna()
    if len(wide) < 4 or wide.shape[1] < 2:
        raise ValueError("too few units or periods to estimate pre-treatment slopes")
    time = wide.columns.to_numpy(dtype=float)
    centered = time - time.mean()
    slopes = wide.to_numpy(dtype=float) @ centered / float(centered @ centered)
    is_treated = treated_by_unit.reindex(wide.index).astype(bool).to_numpy()
    return welch_test(slopes[~is_treated], slopes[is_treated])


def event_study(
    panel: pd.DataFrame,
    window: int = 10,
    unit_col: str = "geo",
    time_col: str = "day",
    outcome_col: str = "y",
    treated_col: str = "treated",
    post_col: str = "post",
) -> pd.DataFrame:
    """Treated-minus-control gap in windows of `window` time steps, relative
    to the last window before treatment. Before treatment the gaps should
    scatter around zero without a direction."""
    if window < 1:
        raise ValueError("window must be at least one time step")
    treated_by_unit = panel.groupby(unit_col)[treated_col].first()
    start = panel.loc[panel[post_col], time_col].min()
    if pd.isna(start) or start <= panel[time_col].min():
        raise ValueError("panel needs both pre and post periods")
    bucket = np.floor((panel[time_col] - start) / window).astype(int)
    reference = panel[bucket == -1]
    rows = []
    for index in sorted(bucket.unique()):
        if index == -1:
            gap, low, high = 0.0, 0.0, 0.0
        else:
            test = _unit_delta_test(
                reference, panel[bucket == index], treated_by_unit, unit_col, outcome_col
            )
            gap, low, high = test.estimate, test.ci_low, test.ci_high
        rows.append((index * window, index >= 0, gap, low, high))
    return pd.DataFrame(rows, columns=["steps_from_start", "post", "gap", "ci_low", "ci_high"])


def diff_in_diff(
    panel: pd.DataFrame,
    unit_col: str = "geo",
    time_col: str = "day",
    outcome_col: str = "y",
    treated_col: str = "treated",
    post_col: str = "post",
    pretrend_alpha: float = 0.05,
) -> DidResult:
    """Two-group DiD on a unit x time panel."""
    missing = {unit_col, time_col, outcome_col, treated_col, post_col} - set(panel.columns)
    if missing:
        raise ValueError(f"panel is missing columns: {sorted(missing)}")

    treated_by_unit = panel.groupby(unit_col)[treated_col].first()
    pre = panel[~panel[post_col]]
    post = panel[panel[post_col]]
    if pre.empty or post.empty:
        raise ValueError("panel needs both pre and post periods")

    # Placebo: DiD across the two halves of the pre period (truth is zero).
    median_pre_time = pre[time_col].median()
    placebo = _unit_delta_test(
        pre[pre[time_col] <= median_pre_time],
        pre[pre[time_col] > median_pre_time],
        treated_by_unit,
        unit_col,
        outcome_col,
    )
    if placebo.p_value < pretrend_alpha:
        raise AssumptionViolation(
            f"parallel-trends placebo failed (placebo ATT "
            f"{placebo.estimate:+.5f}, p={placebo.p_value:.2e}): treated and "
            "control units were already diverging before treatment; DiD is not "
            "identified on this panel"
        )

    main = _unit_delta_test(pre, post, treated_by_unit, unit_col, outcome_col)
    slope = _pretrend_slope(pre, treated_by_unit, unit_col, time_col, outcome_col)
    # A constant differential trend biases the estimate by slope x distance.
    distance = float(post[time_col].mean() - pre[time_col].mean())
    nearest = max(main.ci_low, -main.ci_high, 0.0)
    return DidResult(
        att=main.estimate,
        ci_low=main.ci_low,
        ci_high=main.ci_high,
        p_value=main.p_value,
        placebo_p_value=placebo.p_value,
        n_treated_units=int(treated_by_unit.sum()),
        n_control_units=int((~treated_by_unit.astype(bool)).sum()),
        pretrend_slope=slope.estimate,
        pretrend_slope_low=slope.ci_low,
        pretrend_slope_high=slope.ci_high,
        breakdown_slope=nearest / distance,
    )
