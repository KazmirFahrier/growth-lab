"""Validated churn prediction service schemas."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class PredictionRequest(BaseModel):
    """One bounded churn prediction request.

    The billing fields describe the same `tenure_days` in different ways, so
    they have to agree with each other. A caller that computes one of them
    differently from the training pipeline gets an error, not a wrong score.
    """

    model_config = ConfigDict(extra="forbid")

    user_id: int = Field(ge=0)
    channel: Literal["display", "organic", "search", "social", "video"]
    plan: Literal["basic", "pro"]
    tenure_days: int = Field(ge=0, le=36_500)
    txn_count_obs: int = Field(ge=0, le=1_000_000)
    total_spend_obs: float = Field(ge=0.0, le=1_000_000_000, allow_inf_nan=False)
    avg_txn_amount_obs: float = Field(ge=0.0, le=1_000_000_000, allow_inf_nan=False)
    days_since_last_txn: int = Field(ge=0, le=36_500)
    txn_freq_monthly: float = Field(ge=0.0, le=1_000_000, allow_inf_nan=False)
    had_fraud_obs: Literal[0, 1]
    signup_dow: int = Field(ge=0, le=6)
    signup_month: int = Field(ge=1, le=12)

    @model_validator(mode="after")
    def billing_fields_agree(self) -> PredictionRequest:
        count = self.txn_count_obs
        if self.days_since_last_txn > self.tenure_days:
            raise ValueError("days_since_last_txn must not exceed tenure_days")
        if count == 0 and (self.total_spend_obs or self.avg_txn_amount_obs or self.had_fraud_obs):
            raise ValueError("a customer without transactions has no spend and no fraud")
        if abs(self.avg_txn_amount_obs * count - self.total_spend_obs) > 0.01 * (count + 1):
            raise ValueError("total_spend_obs must equal txn_count_obs x avg_txn_amount_obs")
        monthly = 30.0 * count / self.tenure_days if self.tenure_days else 0.0
        if abs(self.txn_freq_monthly - monthly) > 0.01:
            raise ValueError("txn_freq_monthly must equal transactions per 30 days of tenure")
        return self


class BatchPredictionRequest(BaseModel):
    """A bounded prediction batch."""

    model_config = ConfigDict(extra="forbid")
    users: list[PredictionRequest] = Field(min_length=1, max_length=1000)


class PredictionResponse(BaseModel):
    user_id: int
    churn_probability: float = Field(ge=0.0, le=1.0)
    churn_prediction: bool
    model_version: str
    timestamp: datetime


class BatchPredictionResponse(BaseModel):
    predictions: list[PredictionResponse]
    model_version: str


class HealthResponse(BaseModel):
    status: str
    model_version: str
    model_loaded_at: datetime | None
    uptime_seconds: float


class ModelMetadataResponse(BaseModel):
    model_version: str
    feature_names: list[str]
    training_date: str
    cutoff_days: int
    horizon_days: int
    n_users: int
    churn_rate: float
    best_model: str
    best_test_auc: float
    final_test_auc: float
    selection_method: str
    selection_metric: str
    selection_rule: str
    selection_folds: int
    selection_cv_mean_auc: float
    selection_cv_std_auc: float
