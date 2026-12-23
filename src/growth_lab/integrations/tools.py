"""growth-lab's models and warehouse, exposed as agent-callable tools.

These are the tools campaign-copilot's agent loop can mount to answer
questions like "should we shift budget to channel B?" with numbers that are
measured, not asserted: every value in a tool's `content` also appears in
its `data`, so the grounding checker can license each claim.

Failures are results with machine-readable codes, never exceptions.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import numpy.typing as npt

from growth_lab.forecasting import MIN_HISTORY_DAYS, HoltWinters
from growth_lab.integrations.contract import ToolResult, ToolSpec
from growth_lab.marketing import (
    ChannelResponse,
    fit_geometric_ltv,
    mix_at_total,
    optimal_allocation,
    reallocation_gain,
    revenue_of,
)
from growth_lab.warehouse.semantic import (
    DIMENSIONS,
    METRICS,
    MetricFilters,
    compute_metrics,
    parameterized_metric_query,
)


def _name_list(value: Any) -> list[str] | None:
    """A list of names, or None when the caller sent anything else."""
    if value is None:
        return []
    if not isinstance(value, (list, tuple)) or not all(isinstance(v, str) for v in value):
        return None
    return list(value)


def _number(value: Any) -> float | None:
    """A finite number, or None. Text and booleans are not numbers."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if math.isfinite(value) else None


def _connect(db_path: Path) -> duckdb.DuckDBPyConnection | ToolResult:
    if not db_path.exists():
        return ToolResult.failure(
            "WAREHOUSE_UNAVAILABLE",
            f"no warehouse at {db_path}; run `python -m growth_lab build` first",
        )
    try:
        return duckdb.connect(str(db_path), read_only=True)
    except duckdb.Error:
        return ToolResult.failure("WAREHOUSE_UNAVAILABLE", "warehouse could not be opened")


@dataclass
class QueryGrowthMetricsTool:
    """Semantic-layer metrics: ratio-of-sums by construction."""

    db_path: Path

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="query_growth_metrics",
            description=(
                "Compute governed growth metrics (ratio-of-sums semantic layer). "
                f"Known metrics: {', '.join(sorted(METRICS))}. Optional grouping "
                "by 'channel' or 'date', and structured filters (channel, start_date, "
                "end_date). SQL text is never accepted."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "metrics": {"type": "array", "items": {"type": "string"}},
                    "by": {"type": "array", "items": {"type": "string"}},
                    "filters": {
                        "type": "object",
                        "properties": {
                            "channel": {"type": "string", "maxLength": 128},
                            "start_date": {"type": "string", "format": "date"},
                            "end_date": {"type": "string", "format": "date"},
                        },
                        "additionalProperties": False,
                    },
                },
                "required": ["metrics"],
                "additionalProperties": False,
            },
        )

    def run(self, **kwargs: Any) -> ToolResult:
        metrics = _name_list(kwargs.get("metrics"))
        if metrics is None:
            return ToolResult.failure("INVALID_METRIC", "metrics must be a list of names")
        by = _name_list(kwargs.get("by"))
        if by is None:
            return ToolResult.failure("INVALID_DIMENSION", "by must be a list of names")
        unknown = [m for m in metrics if m not in METRICS]
        if not metrics or unknown:
            return ToolResult.failure(
                "INVALID_METRIC",
                f"unknown metric(s) {unknown}; known: {sorted(METRICS)}",
            )
        if len(set(metrics)) != len(metrics):
            return ToolResult.failure("INVALID_METRIC", "each metric may be requested once")
        if len(set(by)) != len(by):
            return ToolResult.failure("INVALID_DIMENSION", "each dimension may be used once")
        invalid_dimensions = [dimension for dimension in by if dimension not in DIMENSIONS]
        if invalid_dimensions:
            return ToolResult.failure(
                "INVALID_DIMENSION",
                f"unknown dimension(s) {invalid_dimensions}; known: {sorted(DIMENSIONS)}",
            )
        if "where" in kwargs:
            return ToolResult.failure(
                "UNSAFE_FILTER",
                "raw SQL filters are not accepted; use the structured filters object",
            )
        raw_filters = kwargs.get("filters")
        if raw_filters is not None and not isinstance(raw_filters, dict):
            return ToolResult.failure("INVALID_FILTER", "filters must be an object")
        try:
            filters = MetricFilters.from_mapping(raw_filters)
        except ValueError as error:
            return ToolResult.failure("INVALID_FILTER", str(error))
        con = _connect(self.db_path)
        if isinstance(con, ToolResult):
            return con
        try:
            frame = compute_metrics(con, metrics, by=by or None, filters=filters)
        except duckdb.Error:
            return ToolResult.failure("WAREHOUSE_QUERY_FAILED", "metric query failed")
        finally:
            con.close()
        serialized = frame.to_json(orient="records", date_format="iso")
        if serialized is None:
            return ToolResult.failure("WAREHOUSE_QUERY_FAILED", "metric result could not serialize")
        rows = json.loads(serialized)
        sql, parameters = parameterized_metric_query(metrics, by=by or None, filters=filters)
        return ToolResult.success(
            f"{len(rows)} row(s) for {', '.join(metrics)}" + (f" by {', '.join(by)}" if by else ""),
            row_count=len(rows),
            rows=rows,
            sql=sql,
            parameters=[
                value.isoformat() if hasattr(value, "isoformat") else value for value in parameters
            ],
        )


@dataclass
class LtvSummaryTool:
    """Censored-geometric LTV by plan and acquisition channel."""

    db_path: Path

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="ltv_summary",
            description=(
                "Customer lifetime value from billing history: censored-geometric "
                "churn MLE per plan, plus average LTV by acquisition channel."
            ),
            input_schema={"type": "object", "properties": {}},
        )

    def run(self, **kwargs: Any) -> ToolResult:
        con = _connect(self.db_path)
        if isinstance(con, ToolResult):
            return con
        try:
            import pandas as pd

            users = con.execute(
                "SELECT user_id, signup_date, channel, is_paid AS subscribed, plan "
                "FROM marts.dim_users"
            ).df()
            txns = con.execute(
                "SELECT txn_id, user_id, txn_date, amount, is_fraud FROM marts.fct_transactions"
            ).df()
            row = con.execute("SELECT max(date) FROM marts.mart_daily_channel").fetchone()
        except duckdb.Error:
            return ToolResult.failure("WAREHOUSE_QUERY_FAILED", "LTV query failed")
        finally:
            con.close()
        if row is None or row[0] is None:
            return ToolResult.failure("WAREHOUSE_EMPTY", "no dated data in the warehouse")
        estimate = fit_geometric_ltv(users, txns, pd.Timestamp(row[0]))
        plans = [
            {
                "plan": p.plan,
                "monthly_churn": round(p.monthly_churn, 4),
                "ltv": round(p.ltv, 2),
            }
            for p in estimate.plans
        ]
        return ToolResult.success(
            f"LTV estimated for {len(plans)} plan(s)",
            plans=plans,
            by_channel=estimate.by_channel.round(2).to_dict(orient="records"),
        )


@dataclass
class ForecastRevenueTool:
    """Holt-Winters revenue outlook."""

    db_path: Path
    max_horizon: int = 56

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="forecast_revenue",
            description="Forecast total daily revenue with additive Holt-Winters.",
            input_schema={
                "type": "object",
                "properties": {
                    "horizon_days": {"type": "integer", "minimum": 1, "maximum": self.max_horizon}
                },
                "required": ["horizon_days"],
            },
        )

    def run(self, **kwargs: Any) -> ToolResult:
        requested = _number(kwargs.get("horizon_days"))
        if (
            requested is None
            or not requested.is_integer()
            or not 1 <= requested <= self.max_horizon
        ):
            return ToolResult.failure(
                "INVALID_HORIZON",
                f"horizon_days must be a whole number in [1, {self.max_horizon}]",
            )
        horizon = int(requested)
        con = _connect(self.db_path)
        if isinstance(con, ToolResult):
            return con
        try:
            series = con.execute(
                "SELECT date, SUM(revenue) AS revenue FROM marts.mart_daily_channel "
                "GROUP BY date ORDER BY date"
            ).df()
        except duckdb.Error:
            return ToolResult.failure("WAREHOUSE_QUERY_FAILED", "forecast query failed")
        finally:
            con.close()
        if len(series) < MIN_HISTORY_DAYS:
            return ToolResult.failure(
                "INSUFFICIENT_HISTORY",
                f"at least {MIN_HISTORY_DAYS} daily observations are required",
            )
        model = HoltWinters()
        model.fit(series["revenue"].to_numpy(dtype=np.float64))
        point = model.predict(horizon)
        return ToolResult.success(
            f"forecast for the next {horizon} day(s)",
            horizon_days=horizon,
            total=round(float(point.sum()), 2),
            daily=[round(float(v), 2) for v in point],
        )


@dataclass(frozen=True)
class _MmmArtifact:
    """The curves written by `python -m growth_lab export-mmm`."""

    responses: tuple[ChannelResponse, ...]
    draws: tuple[tuple[ChannelResponse, ...], ...]
    current: npt.NDArray[np.float64]
    source: str


def _load_mmm_artifact(path: Path) -> _MmmArtifact:
    """Read and validate the artifact. Raises ValueError when it is unusable."""
    try:
        params = json.loads(path.read_text())
        channels = params["channels"]
        names = [str(c["name"]) for c in channels]
        responses = tuple(
            ChannelResponse(c["name"], c["beta"], c["decay"], c["half_sat"]) for c in channels
        )
        current = np.array([float(c["current_daily_spend"]) for c in channels])
        # A bootstrap round can push a weak channel slightly below zero. Such a
        # channel earns nothing in that round.
        draws = tuple(
            tuple(
                ChannelResponse(name, max(float(beta), 0.0), float(decay), float(half_sat))
                for name, beta, decay, half_sat in zip(names, *curves, strict=True)
            )
            for curves in zip(
                *(params.get("draws", {}).get(k, []) for k in ("beta", "decay", "half_sat")),
                strict=True,
            )
        )
        if not responses:
            raise ValueError("no channels")
        mix_at_total(current, 1.0)
    except (AttributeError, OSError, KeyError, TypeError, ValueError) as error:
        raise ValueError(f"invalid MMM parameter artifact at {path}") from error
    return _MmmArtifact(
        responses, draws, current, str(params.get("source", "fitted MMM parameters"))
    )


@dataclass
class BudgetPlannerTool:
    """Optimal budget split over MMM response curves — the bridge's demo:
    'should we shift budget to channel B?' answered from measured curves."""

    params_path: Path

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="plan_budget",
            description=(
                "Split a total daily media budget across channels to maximize "
                "steady-state revenue, using fitted MMM response curves "
                "(adstock + saturation). The gain is measured against today's "
                "split at the same total, with the optimizer's own optimism "
                "removed when the artifact carries bootstrap rounds."
            ),
            input_schema={
                "type": "object",
                "properties": {"total_daily_budget": {"type": "number", "minimum": 1}},
                "required": ["total_daily_budget"],
            },
        )

    def is_ready(self) -> bool:
        """Whether the artifact exists and is valid."""
        try:
            _load_mmm_artifact(self.params_path)
        except ValueError:
            return False
        return True

    def run(self, **kwargs: Any) -> ToolResult:
        budget = _number(kwargs.get("total_daily_budget"))
        if budget is None or budget <= 0:
            return ToolResult.failure(
                "INVALID_BUDGET", "total_daily_budget must be a positive number"
            )
        if not self.params_path.exists():
            return ToolResult.failure(
                "NO_MMM_PARAMS",
                f"no fitted MMM parameters at {self.params_path}; "
                "run `python -m growth_lab export-mmm` first",
            )
        try:
            artifact = _load_mmm_artifact(self.params_path)
        except ValueError:
            return ToolResult.failure("INVALID_MMM_PARAMS", "MMM parameter artifact is invalid")

        responses = artifact.responses
        allocation = optimal_allocation(responses, budget)
        mix = mix_at_total(artifact.current, budget)
        today = revenue_of(responses, artifact.current)
        same_total = revenue_of(responses, mix)
        claimed = allocation.expected_daily_revenue - same_total
        shifts: list[dict[str, str | float]] = [
            {
                "channel": name,
                "current": round(float(current), 2),
                "current_mix_at_budget": round(float(scaled), 2),
                "recommended": round(float(spend), 2),
                "change": round(float(spend) - float(scaled), 2),
            }
            for name, current, scaled, spend in zip(
                allocation.channels, artifact.current, mix, allocation.daily_spend, strict=True
            )
        ]
        biggest = max(shifts, key=lambda s: abs(float(str(s["change"]))))
        data: dict[str, Any] = {
            "total_daily_budget": budget,
            "current_total_daily_spend": round(float(artifact.current.sum()), 2),
            "shifts": shifts,
            "expected_daily_revenue_today": round(today, 2),
            "expected_daily_revenue_current_mix": round(same_total, 2),
            "expected_daily_revenue_optimal": round(allocation.expected_daily_revenue, 2),
            "effect_of_changing_the_total": round(same_total - today, 2),
            "uplift_on_fitted_curves": round(claimed, 2),
            "source": artifact.source,
        }
        if artifact.draws:
            gain = reallocation_gain(responses, artifact.draws, artifact.current, budget)
            data |= {
                "expected_daily_uplift": round(gain.corrected, 2),
                "uplift_low": round(gain.low, 2),
                "uplift_high": round(gain.high, 2),
                "interval_percent": round(100 * gain.level, 1),
            }
            headline = (
                f"worth about {gain.corrected:+,.2f} a day over today's split at the same "
                f"total ({100 * gain.level:.0f}% range {gain.low:+,.2f} to {gain.high:+,.2f})"
            )
        else:
            data["expected_daily_uplift"] = round(claimed, 2)
            headline = (
                f"worth {claimed:+,.2f} a day over today's split at the same total on the "
                "fitted curves, which is optimistic (no bootstrap rounds in the artifact)"
            )
        return ToolResult.success(
            f"the recommended split of {budget:,.2f} a day is {headline}; "
            f"largest shift: {biggest['channel']} {biggest['change']:+,.2f}",
            **data,
        )


def default_toolkit(db_path: Path, mmm_params_path: Path) -> tuple[Any, ...]:
    """The set campaign-copilot mounts."""
    return (
        QueryGrowthMetricsTool(db_path),
        LtvSummaryTool(db_path),
        ForecastRevenueTool(db_path),
        BudgetPlannerTool(mmm_params_path),
    )
