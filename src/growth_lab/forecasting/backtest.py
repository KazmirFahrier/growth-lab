"""Rolling-origin backtesting with leakage-proof slicing.

The harness owns the train/test boundary: models only ever receive the
training slice, and every metric is computed on observations the model never
saw. The headline score is the relative MAE: the model's error divided by the
seasonal-naive error on the *same folds*, so "beats the baseline" is an
apples-to-apples claim. (It is not the textbook MASE, which divides by the
naive error on the training data.)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from growth_lab.forecasting.models import MIN_HISTORY_DAYS, Forecaster, SeasonalNaive

FloatArray = np.typing.NDArray[np.float64]

QUANTILES = (0.1, 0.5, 0.9)
CALIBRATION_WINDOWS = 8  # past forecasts whose errors set the width of the band


@dataclass(frozen=True)
class BacktestResult:
    n_folds: int
    horizon: int
    mae: float
    rmse: float
    relative_mae: float  # MAE over the seasonal-naive MAE on identical folds
    pinball: dict[float, float]  # per requested quantile
    band_coverage: float  # share of actuals inside P10..P90, should be near 0.8

    def beats_baseline(self) -> bool:
        return self.relative_mae < 1.0


def _pinball_loss(actual: FloatArray, forecast: FloatArray, q: float) -> float:
    diff = actual - forecast
    return float(np.mean(np.where(diff >= 0, q * diff, (q - 1.0) * diff)))


def _past_errors(model: Forecaster, train: FloatArray, horizon: int, n_windows: int) -> FloatArray:
    """Errors of forecasts the same model would have made earlier.

    Each window refits a fresh model on the data before it and forecasts the
    full horizon, exactly like the forecast that needs the band. Windows end
    where the next one starts, so the errors cover the recent past once.
    """
    shortest = max(len(train) // 2, MIN_HISTORY_DAYS)
    errors: list[FloatArray] = []
    for k in range(1, n_windows + 1):
        origin = len(train) - k * horizon
        if origin < shortest:
            break
        probe = type(model)()
        probe.fit(train[:origin])
        errors.append(train[origin : origin + horizon] - probe.predict(horizon))
    if not errors:
        raise ValueError("history is too short to estimate forecast errors")
    return np.concatenate(errors)


def _quantile_forecasts(
    model: Forecaster, train: FloatArray, point: FloatArray, n_windows: int
) -> dict[float, FloatArray]:
    """Quantile paths: the median IS the point forecast; tails are the point
    plus empirical quantiles of the model's own past forecast errors."""
    errors = _past_errors(model, train, len(point), n_windows)
    return {q: point if q == 0.5 else point + float(np.quantile(errors, q)) for q in QUANTILES}


def rolling_origin_backtest(
    model: Forecaster,
    series: FloatArray,
    first_origin: int,
    horizon: int = 14,
    step: int = 28,
    calibration_windows: int = CALIBRATION_WINDOWS,
) -> BacktestResult:
    """Walk the origin forward; at each fold fit on [0, origin) and score
    the next `horizon` observations.

    Each calibration window costs one more fit per fold. Fewer windows make
    the P10 and P90 paths rougher and leave the point forecast unchanged.
    """
    if calibration_windows < 1:
        raise ValueError("at least one calibration window is required")
    n = len(series)
    if first_origin + horizon > n:
        raise ValueError("first origin leaves no room for a single fold")

    abs_errors: list[float] = []
    sq_errors: list[float] = []
    naive_abs_errors: list[float] = []
    pinball_sums: dict[float, list[float]] = {q: [] for q in QUANTILES}
    inside_band: list[float] = []

    origin = first_origin
    n_folds = 0
    while origin + horizon <= n:
        train = series[:origin]
        actual = series[origin : origin + horizon]

        model.fit(train)
        point = model.predict(horizon)

        baseline = SeasonalNaive()
        baseline.fit(train)
        naive_point = baseline.predict(horizon)

        abs_errors.extend(np.abs(actual - point).tolist())
        sq_errors.extend(((actual - point) ** 2).tolist())
        naive_abs_errors.extend(np.abs(actual - naive_point).tolist())

        quantile_paths = _quantile_forecasts(model, train, point, calibration_windows)
        for q, path in quantile_paths.items():
            pinball_sums[q].append(_pinball_loss(actual, path, q))
        inside = (actual >= quantile_paths[0.1]) & (actual <= quantile_paths[0.9])
        inside_band.append(float(inside.mean()))

        origin += step
        n_folds += 1

    naive_mae = float(np.mean(naive_abs_errors))
    if naive_mae == 0:
        raise RuntimeError("seasonal-naive is perfect on this series; relative MAE undefined")
    mae = float(np.mean(abs_errors))
    return BacktestResult(
        n_folds=n_folds,
        horizon=horizon,
        mae=mae,
        rmse=float(np.sqrt(np.mean(sq_errors))),
        relative_mae=mae / naive_mae,
        pinball={q: float(np.mean(v)) for q, v in pinball_sums.items()},
        band_coverage=float(np.mean(inside_band)),
    )
