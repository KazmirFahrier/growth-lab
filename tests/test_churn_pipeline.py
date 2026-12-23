"""Integration tests for the churn prediction pipeline.

Tests the end-to-end flow: simulate → warehouse → features → train → predict.
All tests are self-contained and deterministic (fixed seed).
"""

from __future__ import annotations

import json
import shutil
import tempfile
from collections.abc import Iterator
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import numpy.typing as npt
import pandas as pd
import pytest
from fastapi.testclient import TestClient

import growth_lab.churn.features as churn_features
import growth_lab.churn.train as churn_train
from growth_lab.churn.features import (
    ALL_FEATURE_NAMES,
    BILLING_PERIOD_DAYS,
    DEFAULT_CUTOFF_DAYS,
    build_training_set,
)
from growth_lab.serve.app import _build_feature_vector, create_app
from growth_lab.serve.schemas import PredictionRequest
from growth_lab.service import Settings
from growth_lab.simulator.generate import simulate
from growth_lab.simulator.params import load_truth
from growth_lab.warehouse.load import build_all


@pytest.fixture(scope="module")
def db_path() -> Iterator[Path]:
    """Build a warehouse once for all churn tests."""
    truth = load_truth()
    sim = simulate(truth, seed=42)
    with tempfile.TemporaryDirectory() as tmpdir:
        db = Path(tmpdir) / "test_growth_lab.duckdb"
        build_all(sim, db)
        yield db


def _train_into(db_path: Path, directory: Path) -> Path:
    """Train on the test warehouse and write the bundle to `directory`."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(churn_train, "MODEL_DIR", directory)
        patch.setattr(churn_features, "FEATURE_NAMES_PATH", directory / "feature_names.json")
        churn_train.train_pipeline(db_path, register_model=False)
    return directory


class TestFeatureEngineering:
    def test_build_training_set_returns_data(self, db_path: Path) -> None:
        ts = build_training_set(db_path, cutoff_days=60, horizon_days=30)
        assert ts.n_users > 0, "Expected some eligible users"
        assert len(ts.X) == ts.n_users
        assert len(ts.y) == ts.n_users
        assert 0.0 < ts.churn_rate < 1.0, "Churn rate should be in (0,1)"

    def test_feature_names_match_expected(self, db_path: Path) -> None:
        ts = build_training_set(db_path)
        expected = {
            "txn_count_obs",
            "total_spend_obs",
            "avg_txn_amount_obs",
            "days_since_last_txn",
            "txn_freq_monthly",
            "had_fraud_obs",
            "signup_dow",
            "signup_month",
        }
        # Categorical dummies vary by run, but core numerics must exist
        assert expected <= set(ts.feature_names), f"Missing: {expected - set(ts.feature_names)}"

    def test_no_negative_values(self, db_path: Path) -> None:
        ts = build_training_set(db_path)
        numeric = ts.X.select_dtypes(include=[np.number])
        assert (numeric.min() >= 0).all(), "All numeric features should be non-negative"

    def test_temporal_split_is_clean(self, db_path: Path) -> None:
        """Features come from days before the cutoff, labels from days after."""
        ts = build_training_set(db_path, cutoff_days=60, horizon_days=30)
        assert (ts.X["days_since_last_txn"] > 0).all()
        assert (ts.X["days_since_last_txn"] <= 60).all()

    def test_customers_who_already_left_are_not_scored(self, db_path: Path) -> None:
        """Somebody who missed a bill before the cutoff has already churned.
        With them in the data, one line of code ("no bill lately") reaches an
        AUC of 0.76 and the model looks good for the wrong reason."""
        ts = build_training_set(db_path)
        assert ts.n_inactive_excluded > 0
        assert (ts.X["days_since_last_txn"] <= BILLING_PERIOD_DAYS).all()
        assert (ts.X["txn_count_obs"] > 0).all()
        # the churn rate is now one month of churn, not two stacked months
        assert ts.churn_rate < 0.12

    def test_one_observation_window_everywhere(self) -> None:
        root = Path(__file__).resolve().parents[1]
        assert "--cutoff-days" not in (root / "Dockerfile").read_text()
        workflow = (root / ".github" / "workflows" / "ci.yml").read_text()
        assert f'"tenure_days":{DEFAULT_CUTOFF_DAYS},' in workflow


class TestTrainingPipeline:
    def test_train_pipeline_runs(self, db_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        evaluation_calls: list[str] = []
        original_eval = churn_train._eval_model

        def record_eval(
            model: Any,
            X_test: pd.DataFrame,
            y_test: npt.NDArray[np.int64],
            name: str,
        ) -> dict[str, float]:
            evaluation_calls.append(name)
            return original_eval(model, X_test, y_test, name)

        monkeypatch.setattr(churn_train, "_eval_model", record_eval)
        _results = churn_train.train_pipeline(
            db_path,
            cutoff_days=60,
            horizon_days=30,
            register_model=False,
        )
        card = _results.get("model_card", {})
        assert isinstance(card, dict)
        selected_model = card.get("best_model")
        assert evaluation_calls == [selected_model]
        assert card.get("best_test_auc", 0) > 0
        assert card.get("selection_method") == "temporal_cross_validation"
        assert card.get("selection_metric") == "roc_auc"
        assert card.get("selection_folds", 0) >= 2
        assert set(card.get("candidate_cv_auc", {})) == {
            "dummy",
            "plan_rate",
            "logistic",
            "random_forest",
            "xgboost",
        }
        candidate_scores = card.get("candidate_cv_auc", {})
        fold_scores = {name: s["fold_scores"] for name, s in candidate_scores.items()}
        assert selected_model == churn_train._simplest_within_one_standard_error(fold_scores)
        assert card.get("cutoff_days") == 60 and card.get("horizon_days") == 30
        # Honest size of the signal: in this simulator churn depends on the
        # plan and on nothing else, so nothing can score much above this.
        assert 0.5 < card["final_test_auc"] < 0.65
        assert all(
            len(summary["fold_scores"]) == card["selection_folds"]
            for summary in candidate_scores.values()
        )
        assert card.get("final_test_auc") == card.get("best_test_auc")
        assert set(card.get("test_metrics", {})) == {
            f"{selected_model}_roc_auc",
            f"{selected_model}_avg_precision",
            f"{selected_model}_log_loss",
            f"{selected_model}_brier",
            f"{selected_model}_accuracy",
            f"{selected_model}_calibration_bins",
            f"{selected_model}_ece",
        }
        json.dumps(card, default=str)

    def test_complexity_has_to_beat_the_noise(self) -> None:
        select = churn_train._simplest_within_one_standard_error
        noisy = {"simple": [0.55, 0.60, 0.50], "complex": [0.56, 0.61, 0.51]}
        assert select(noisy) == "simple"
        clear = {"simple": [0.55, 0.56, 0.55], "complex": [0.70, 0.71, 0.70]}
        assert select(clear) == "complex"


class TestServingSchema:
    def test_feature_vector_shape(self) -> None:
        req = PredictionRequest(
            user_id=1,
            channel="search",
            plan="pro",
            tenure_days=60,
            txn_count_obs=2,
            total_spend_obs=39.98,
            avg_txn_amount_obs=19.99,
            days_since_last_txn=30,
            txn_freq_monthly=1.0,
            had_fraud_obs=0,
            signup_dow=2,
            signup_month=3,
        )
        vec = _build_feature_vector(req)
        assert list(vec.columns) == ALL_FEATURE_NAMES

    def test_prediction_request_validation(self) -> None:
        """Invalid requests should raise validation errors."""
        with pytest.raises(ValueError):
            PredictionRequest(
                user_id=1,
                channel="search",
                plan="pro",
                tenure_days=-1,
                txn_count_obs=0,
                total_spend_obs=0,
                avg_txn_amount_obs=0,
                days_since_last_txn=0,
                txn_freq_monthly=0,
                had_fraud_obs=0,
                signup_dow=0,
                signup_month=1,
            )


class TestMonitoring:
    def test_drift_monitor(self) -> None:
        from growth_lab.monitor.drift import DriftMonitor

        rng = np.random.default_rng(42)

        def sample(n: int, shift: float = 0.0) -> pd.DataFrame:
            return pd.DataFrame({"a": rng.normal(shift, 1, n), "b": rng.normal(5, 2, n)})

        monitor = DriftMonitor()
        monitor.set_reference(sample(5000), rng.beta(2, 18, 5000))
        same = monitor.check(sample(2000), rng.beta(2, 18, 2000))
        assert not same.any_drift and not same.prediction_drift_detected
        assert same.warning == ""

        moved = monitor.check(sample(2000, shift=0.5), rng.beta(4, 16, 2000))
        assert moved.features_drifted == ["a"]
        assert moved.prediction_drift_detected

    def test_drift_monitor_gives_no_verdict_on_small_samples(self) -> None:
        """At the default threshold 100 rows raise a false alarm for about one
        unchanged feature in seven."""
        from growth_lab.monitor.drift import DriftMonitor

        rng = np.random.default_rng(1)
        monitor = DriftMonitor()
        monitor.set_reference(pd.DataFrame({"a": rng.normal(0, 1, 5000)}))
        report = monitor.check(pd.DataFrame({"a": rng.normal(3, 1, 100)}))
        assert not report.any_drift
        assert "Too few rows" in report.warning

    def test_monitoring_job_runs_on_the_trained_model(self, db_path: Path, tmp_path: Path) -> None:
        from growth_lab.monitor.job import CALENDAR_FEATURES, run_churn_monitor

        report = run_churn_monitor(db_path, _train_into(db_path, tmp_path))
        assert report["n_current"] >= 1000
        assert report["problems"] == []
        assert set(report["drift_scores"]) == set(ALL_FEATURE_NAMES) - set(CALENDAR_FEATURES)

        old = datetime(2030, 1, 1, tzinfo=timezone.utc)
        stale = run_churn_monitor(db_path, tmp_path, max_age_hours=48, reference_time=old)
        assert any("old" in p or "stale" in p.lower() for p in stale["problems"])

    def test_monitoring_job_stays_quiet_on_an_unchanged_business(
        self, db_path: Path, tmp_path: Path
    ) -> None:
        """Run the job as it would have run on each of the last ten days. The
        simulated business never changes, so every alarm would be a false one."""
        from growth_lab.monitor.job import run_churn_monitor

        models = _train_into(db_path, tmp_path)
        past = tmp_path / "past.duckdb"
        shutil.copy(db_path, past)
        alarms: dict[int, list[str]] = {}
        for days_ago in range(1, 11):
            with duckdb.connect(str(past)) as con:
                row = con.execute("SELECT MAX(date) FROM raw.ad_spend_daily").fetchone()
                assert row is not None
                for table, column in (
                    ("ad_spend_daily", "date"),
                    ("signups", "signup_date"),
                    ("transactions", "txn_date"),
                ):
                    con.execute(f"DELETE FROM raw.{table} WHERE {column} >= ?", [row[0]])
            report = run_churn_monitor(past, models)
            assert report["n_current"] >= 1000
            if report["problems"]:
                alarms[days_ago] = report["problems"]
        assert alarms == {}

    def test_calibration_monitor(self) -> None:
        from growth_lab.monitor.calibration import CalibrationMonitor

        # Perfectly calibrated predictions
        y_prob = np.array([0.1] * 10 + [0.5] * 10 + [0.9] * 10)
        y_true = np.array([0] * 9 + [1] + [0] * 5 + [1] * 5 + [0] * 1 + [1] * 9)
        monitor = CalibrationMonitor()
        report = monitor.check(y_prob, y_true)
        assert report.ece >= 0.0
        assert report.n_samples == 30

        with pytest.raises(ValueError, match="equal length"):
            monitor.check(y_prob, y_true[:-1])

    def test_health_monitor(self) -> None:
        from growth_lab.monitor.health import HealthMonitor

        monitor = HealthMonitor()
        monitor.record(0.001)
        monitor.record(0.002)
        monitor.record(0.003, is_error=True)
        lat = monitor.latency_report()
        assert lat.n_requests == 3
        assert lat.error_rate > 0.0
        thr = monitor.throughput_report()
        assert thr.total_requests == 3

    def test_data_freshness_uses_warehouse_time(self, tmp_path: Path) -> None:
        from growth_lab.monitor.health import HealthMonitor

        db_path = tmp_path / "freshness.duckdb"
        con = duckdb.connect(str(db_path))
        try:
            con.execute("CREATE SCHEMA raw")
            con.execute("CREATE TABLE raw.transactions AS SELECT DATE '2026-01-02' AS txn_date")
            con.execute("CREATE TABLE raw.signups AS SELECT DATE '2026-01-01' AS signup_date")
        finally:
            con.close()

        monitor = HealthMonitor()
        fresh = monitor.data_freshness(
            db_path,
            reference_time=datetime(2026, 1, 3, tzinfo=timezone.utc),
        )
        assert fresh.is_fresh
        assert fresh.freshness_hours == 24.0
        stale = monitor.data_freshness(
            db_path,
            reference_time=datetime(2026, 1, 5, tzinfo=timezone.utc),
        )
        assert not stale.is_fresh


class TestSealEnforcement:
    def test_churn_package_never_touches_truth(self) -> None:
        """The churn package must be covered by the existing no-truth-leak test."""
        SRC = Path(__file__).resolve().parents[1] / "src" / "growth_lab"
        FORBIDDEN = ("load_truth", "truth.yaml", "simulator.params", "users_latent", "sim_hidden")
        for path in (SRC / "churn").rglob("*.py"):
            text = path.read_text()
            for token in FORBIDDEN:
                assert token not in text, f"{path}: contains {token!r}"

    def test_serve_package_never_touches_truth(self) -> None:
        SRC = Path(__file__).resolve().parents[1] / "src" / "growth_lab"
        FORBIDDEN = ("load_truth", "truth.yaml", "simulator.params", "users_latent", "sim_hidden")
        for path in (SRC / "serve").rglob("*.py"):
            text = path.read_text()
            for token in FORBIDDEN:
                assert token not in text, f"{path}: contains {token!r}"

    def test_monitor_package_never_touches_truth(self) -> None:
        SRC = Path(__file__).resolve().parents[1] / "src" / "growth_lab"
        FORBIDDEN = ("load_truth", "truth.yaml", "simulator.params", "users_latent", "sim_hidden")
        for path in (SRC / "monitor").rglob("*.py"):
            text = path.read_text()
            for token in FORBIDDEN:
                assert token not in text, f"{path}: contains {token!r}"


class TestEndToEndServing:
    """End-to-end: train a model, load it into the serving stack, predict, verify."""

    def test_train_then_predict(self, db_path: Path, tmp_path: Path) -> None:
        """The bundle that training writes is the bundle that the API accepts."""
        _train_into(db_path, tmp_path)
        app = create_app(
            Settings(environment="test"),
            model_path=tmp_path / "churn_model.joblib",
            feature_names_path=tmp_path / "feature_names.json",
            model_card_path=tmp_path / "model_card.json",
        )
        request = {
            "user_id": 1,
            "channel": "search",
            "plan": "pro",
            "tenure_days": 60,
            "txn_count_obs": 2,
            "total_spend_obs": 39.98,
            "avg_txn_amount_obs": 19.99,
            "days_since_last_txn": 30,
            "txn_freq_monthly": 1.0,
            "had_fraud_obs": 0,
            "signup_dow": 2,
            "signup_month": 3,
        }
        with TestClient(app) as client:
            assert client.get("/ready").status_code == 200
            pro = client.post("/predict", json=request)
            basic = client.post(
                "/predict",
                json={
                    **request,
                    "plan": "basic",
                    "total_spend_obs": 19.98,
                    "avg_txn_amount_obs": 9.99,
                },
            )
            model = client.get("/model").json()
        assert pro.status_code == 200 and basic.status_code == 200
        # the one real difference between customers in this simulator
        assert pro.json()["churn_probability"] < basic.json()["churn_probability"]
        assert model["cutoff_days"] == 60 and model["horizon_days"] == 30
