"""Data and prediction drift monitoring.

Compares current prediction request distributions against a stored reference
to detect feature and prediction drift with bounded empirical CDF checks.
Small samples differ by chance: at the default threshold, 100 rows would flag
about one unchanged feature in seven. The monitor therefore gives no verdict
below `min_rows`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone

import numpy as np
import numpy.typing as npt
import pandas as pd

from growth_lab.risk.drift import population_stability_index

FloatArray = npt.NDArray[np.float64]


@dataclass
class DriftReport:
    """Results of a data drift check against the reference baseline."""

    checked_at: datetime
    n_current: int
    n_reference: int
    features_drifted: list[str] = field(default_factory=list)
    drift_scores: dict[str, float] = field(default_factory=dict)
    prediction_drift_detected: bool = False
    prediction_psi: float | None = None
    warning: str = ""

    @property
    def any_drift(self) -> bool:
        return len(self.features_drifted) > 0 or self.prediction_drift_detected


class DriftMonitor:
    """Track data drift between a reference distribution and live predictions."""

    def __init__(self, drift_threshold: float = 0.1, min_rows: int = 1000):
        if not 0.0 < drift_threshold < 1.0:
            raise ValueError("drift_threshold must be between zero and one")
        if min_rows < 10:
            raise ValueError("min_rows must be at least ten")
        self._reference: pd.DataFrame | None = None
        self._reference_scores: FloatArray | None = None
        self._threshold = drift_threshold
        self._min_rows = min_rows

    def set_reference(self, df: pd.DataFrame, prediction_scores: FloatArray | None = None) -> None:
        """Store the reference distribution (typically training data) and the
        scores the model gave to it."""
        if df.empty:
            raise ValueError("reference data must not be empty")
        if prediction_scores is not None and len(prediction_scores) != len(df):
            raise ValueError("reference data and scores must have equal length")
        self._reference = df.copy()
        self._reference_scores = prediction_scores

    def check(
        self, current: pd.DataFrame, prediction_scores: FloatArray | None = None
    ) -> DriftReport:
        """Compare current data against the reference baseline.

        Uses per-feature KS-like statistic: maximum absolute difference in
        empirical CDFs normalized to [0,1]. Features exceeding the threshold
        are flagged as drifted. Predictions are compared with the scores of
        the reference data through the population stability index.
        """
        now = datetime.now(timezone.utc)
        if self._reference is None:
            return DriftReport(
                checked_at=now,
                n_current=len(current),
                n_reference=0,
                warning="No reference distribution set; call set_reference() first.",
            )

        smaller = min(len(current), len(self._reference))
        if smaller < self._min_rows:
            return DriftReport(
                checked_at=now,
                n_current=len(current),
                n_reference=len(self._reference),
                warning=f"Too few rows for a drift check: {smaller} of {self._min_rows}.",
            )

        numeric_cols = current.select_dtypes(include=[np.number]).columns
        common = [c for c in numeric_cols if c in self._reference.columns]
        drifted: list[str] = []
        scores: dict[str, float] = {}

        for col in common:
            ref_vals = self._reference[col].dropna().values
            cur_vals = current[col].dropna().values
            if len(ref_vals) < 10 or len(cur_vals) < 10:
                continue

            # Simple KS-like: max |F_ref(x) - F_cur(x)| over decile edges
            edges = np.quantile(np.concatenate([ref_vals, cur_vals]), np.linspace(0, 1, 11))
            ref_cdf = np.searchsorted(np.sort(ref_vals), edges, side="right") / len(ref_vals)
            cur_cdf = np.searchsorted(np.sort(cur_vals), edges, side="right") / len(cur_vals)
            ks = float(np.max(np.abs(ref_cdf - cur_cdf)))
            scores[col] = ks
            if ks > self._threshold:
                drifted.append(col)

        psi: float | None = None
        pred_drift = False
        if prediction_scores is not None and self._reference_scores is not None:
            comparison = population_stability_index(self._reference_scores, prediction_scores)
            psi, pred_drift = comparison.psi, comparison.status == "alarm"

        return DriftReport(
            checked_at=now,
            n_current=len(current),
            n_reference=len(self._reference),
            features_drifted=drifted,
            drift_scores=scores,
            prediction_drift_detected=pred_drift,
            prediction_psi=psi,
        )


def drift_report(monitor: DriftMonitor, current: pd.DataFrame) -> DriftReport:
    """Convenience: run a drift check and return the report."""
    return monitor.check(current)
