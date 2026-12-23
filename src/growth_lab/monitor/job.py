"""Scheduled check of the churn model against the current warehouse.

    growth-lab-monitor --db data/growth_lab.duckdb --models models

Compares the newest customers with the ones the model was trained on and
prints one JSON report: feature drift, prediction drift, calibration on
customers whose outcome is already known, and the age of the data. The exit
code is 1 when something needs attention, so any scheduler can alert on it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from growth_lab.churn.features import build_training_set
from growth_lab.monitor.calibration import CalibrationMonitor
from growth_lab.monitor.drift import DriftMonitor
from growth_lab.monitor.health import HealthMonitor

# Newer customers signed up in later months, and a window that is not a whole
# number of weeks holds some weekdays more often. That is the calendar, not drift.
CALENDAR_FEATURES = ("signup_month", "signup_dow")
REFERENCE_SHARE = 0.8  # same split as training: the newest 20% are the check


def run_churn_monitor(
    db_path: Path,
    model_dir: Path,
    max_age_hours: float | None = None,
    reference_time: datetime | None = None,
    min_rows: int = 1000,
) -> dict[str, Any]:
    """One monitoring pass. `problems` lists everything that needs a human."""
    card = json.loads((model_dir / "model_card.json").read_text())
    model_path = model_dir / "churn_model.joblib"
    if hashlib.sha256(model_path.read_bytes()).hexdigest() != card["model_sha256"]:
        raise ValueError("churn model checksum does not match the model card")
    model = joblib.load(model_path)

    data = build_training_set(db_path, card["cutoff_days"], card["horizon_days"])
    split = int(len(data.X) * REFERENCE_SHARE)
    scores = np.asarray(model.predict_proba(data.X[card["feature_names"]])[:, 1], dtype=np.float64)
    features = data.X.drop(columns=list(CALENDAR_FEATURES))

    drift_monitor = DriftMonitor(min_rows=min_rows)
    drift_monitor.set_reference(features.iloc[:split], scores[:split])
    drift = drift_monitor.check(features.iloc[split:], scores[split:])
    calibration = CalibrationMonitor().check(scores[split:], data.y[split:])

    problems = [f"feature drift: {name}" for name in drift.features_drifted]
    if drift.prediction_drift_detected:
        problems.append("prediction drift")
    if not calibration.is_calibrated:
        problems.append(calibration.warning)
    report: dict[str, Any] = {
        "n_reference": drift.n_reference,
        "n_current": drift.n_current,
        "drift_scores": {name: round(score, 4) for name, score in drift.drift_scores.items()},
        "prediction_psi": None if drift.prediction_psi is None else round(drift.prediction_psi, 4),
        "calibration_error": round(calibration.ece, 4),
        "warnings": [text for text in (drift.warning, calibration.warning) if text],
    }
    if max_age_hours is not None:
        freshness = HealthMonitor().data_freshness(db_path, max_age_hours, reference_time)
        report["latest_transaction"] = freshness.latest_txn_date
        if not freshness.is_fresh:
            problems.append(freshness.warning)
    report["problems"] = problems
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Check the churn model for drift")
    parser.add_argument("--db", type=Path, default=Path("data/growth_lab.duckdb"))
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument(
        "--max-age-hours",
        type=float,
        default=None,
        help="also fail when the newest transaction is older than this",
    )
    args = parser.parse_args()
    report = run_churn_monitor(args.db, args.models, args.max_age_hours)
    print(json.dumps(report, indent=2))
    raise SystemExit(1 if report["problems"] else 0)


if __name__ == "__main__":
    main()
