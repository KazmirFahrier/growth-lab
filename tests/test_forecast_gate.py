"""Phase 4 gate (forecasting): models must beat seasonal-naive out-of-sample.

A relative MAE of 1 or more fails CI: a model that cannot beat "same day last
week" has not earned its complexity. The size of the win is judged on the
average of several series, because on one series it depends on the seed.
"""

from __future__ import annotations

import numpy as np
import pytest

from growth_lab.forecasting import (
    BoostedStumpsForecaster,
    HoltWinters,
    SeasonalNaive,
    bottom_up_forecast,
    rolling_origin_backtest,
)
from growth_lab.simulator.scenarios import daily_series

FIRST_ORIGIN = 400
HORIZON = 14


@pytest.fixture(scope="module")
def scenario():  # type: ignore[no-untyped-def]
    return daily_series()


def test_holt_winters_beats_baseline(scenario) -> None:  # type: ignore[no-untyped-def]
    result = rolling_origin_backtest(HoltWinters(), scenario.total, FIRST_ORIGIN, HORIZON)
    assert result.n_folds >= 5
    assert result.beats_baseline(), f"Holt-Winters relative MAE {result.relative_mae:.3f} >= 1"


def test_holt_winters_wins_on_average_over_many_series() -> None:
    """One series says little: the ratio runs from about 0.6 to 1.05."""
    ratios = [
        rolling_origin_backtest(
            HoltWinters(),
            daily_series(seed=seed).total,
            FIRST_ORIGIN,
            HORIZON,
            calibration_windows=1,
        ).relative_mae
        for seed in range(1000, 1008)
    ]
    assert np.mean(ratios) < 0.9, f"relative MAE {np.round(ratios, 2).tolist()}"
    assert np.mean(np.array(ratios) < 1.0) >= 0.75


def test_forecast_band_holds_most_of_the_actuals(scenario) -> None:  # type: ignore[no-untyped-def]
    """P10 to P90 should hold about 80%. Widths taken from one-step errors or
    from the fit itself hold about 55%."""
    result = rolling_origin_backtest(HoltWinters(), scenario.total, FIRST_ORIGIN, HORIZON)
    assert 0.70 <= result.band_coverage <= 0.95


def test_boosted_stumps_beat_baseline(scenario) -> None:  # type: ignore[no-untyped-def]
    result = rolling_origin_backtest(
        BoostedStumpsForecaster(),
        scenario.total,
        FIRST_ORIGIN,
        HORIZON,
        calibration_windows=1,  # each window is one more slow fit per fold
    )
    assert result.beats_baseline(), f"boosted stumps relative MAE {result.relative_mae:.3f} >= 1"


def test_quantile_forecasts_are_ordered_and_useful(scenario) -> None:  # type: ignore[no-untyped-def]
    result = rolling_origin_backtest(HoltWinters(), scenario.total, FIRST_ORIGIN, HORIZON)
    naive = rolling_origin_backtest(SeasonalNaive(), scenario.total, FIRST_ORIGIN, HORIZON)
    # median pinball must beat the baseline's median pinball
    assert result.pinball[0.5] < naive.pinball[0.5]
    # tail losses are necessarily smaller than median losses in pinball units
    assert result.pinball[0.1] < result.pinball[0.5]
    assert result.pinball[0.9] < result.pinball[0.5]


def test_seasonal_naive_scores_one_by_construction(scenario) -> None:  # type: ignore[no-untyped-def]
    result = rolling_origin_backtest(SeasonalNaive(), scenario.total, FIRST_ORIGIN, HORIZON)
    assert result.relative_mae == pytest.approx(1.0)


def test_backtest_never_leaks_future_data(scenario) -> None:  # type: ignore[no-untyped-def]
    """A spy model records every history it is fitted on. The harness also
    fits shorter quantile probes, so the checks are: every expected training
    window occurs, and no fit ever sees beyond the last fold's origin."""
    lengths: list[int] = []

    class Spy(SeasonalNaive):
        def fit(self, history) -> None:  # type: ignore[no-untyped-def]
            lengths.append(len(history))
            super().fit(history)

    rolling_origin_backtest(Spy(), scenario.total, FIRST_ORIGIN, HORIZON, step=28)
    expected = set(range(FIRST_ORIGIN, len(scenario.total) - HORIZON + 1, 28))
    assert expected.issubset(set(lengths))
    assert max(lengths) <= max(expected)


def test_bottom_up_hierarchy_is_coherent_and_accurate(scenario) -> None:  # type: ignore[no-untyped-def]
    train = scenario.series[:FIRST_ORIGIN]
    actual_total = scenario.total[FIRST_ORIGIN : FIRST_ORIGIN + HORIZON]

    forecast = bottom_up_forecast(HoltWinters, train, scenario.channels, HORIZON)
    assert np.allclose(forecast.per_channel.sum(axis=1), forecast.total)

    naive = SeasonalNaive()
    naive.fit(scenario.total[:FIRST_ORIGIN])
    naive_mae = float(np.mean(np.abs(actual_total - naive.predict(HORIZON))))
    bu_mae = float(np.mean(np.abs(actual_total - forecast.total)))
    assert bu_mae < naive_mae, "bottom-up total should beat naive on the total"
