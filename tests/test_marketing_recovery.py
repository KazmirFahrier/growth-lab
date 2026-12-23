"""Phase 3 gate: marketing measurement scored against sealed truth.

MMM must recover carryover and ROAS; attribution's over-crediting of the
retargeting channel must be exposed and quantified; LTV hazards must match
the churn parameters; the budget optimizer must provably beat naive
allocations.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from growth_lab.marketing import (
    ChannelResponse,
    MmmDraws,
    MmmFit,
    bootstrap_mmm,
    fit_geometric_ltv,
    fit_mmm,
    last_touch,
    linear_touch,
    markov_removal,
    mix_at_total,
    optimal_allocation,
    reallocation_gain,
    revenue_of,
)
from growth_lab.simulator import SimOutput, Truth
from growth_lab.simulator.scenarios import MmmScenario, journey_paths, mmm_market

# --- MMM --------------------------------------------------------------------


@pytest.fixture(scope="module")
def mmm_scenario():  # type: ignore[no-untyped-def]
    return mmm_market()


@pytest.fixture(scope="module")
def mmm_fit(mmm_scenario):  # type: ignore[no-untyped-def]
    return fit_mmm(
        mmm_scenario.spend,
        mmm_scenario.revenue,
        mmm_scenario.day_of_week,
        mmm_scenario.channels,
    )


def test_mmm_fits_to_the_noise_floor(mmm_scenario, mmm_fit) -> None:  # type: ignore[no-untyped-def]
    """The honest fit-quality bar: residual sd must approach the true noise
    sd, not an arbitrary R2 number (R2's ceiling is set by the DGP)."""
    residual_sd = float((mmm_scenario.revenue - mmm_fit.fitted).std())
    assert residual_sd < 1.15 * mmm_scenario.true_noise_sd
    assert mmm_fit.r_squared > 0.8


def test_mmm_recovers_adstock_decay(mmm_scenario, mmm_fit) -> None:  # type: ignore[no-untyped-def]
    # decay is on a 0.05 grid; small channels identify it weakly, so the
    # bar is "right carryover regime", not the exact grid point
    for c, name in enumerate(mmm_scenario.channels):
        assert abs(mmm_fit.decay[c] - mmm_scenario.true_decay[c]) <= 0.155, name


def test_mmm_recovers_roas(mmm_scenario, mmm_fit) -> None:  # type: ignore[no-untyped-def]
    estimated = mmm_fit.roas(mmm_scenario.spend)
    for c, name in enumerate(mmm_scenario.channels):
        true_val = mmm_scenario.true_roas[c]
        rel_err = abs(estimated[c] - true_val) / true_val
        assert rel_err < 0.20, f"{name}: est {estimated[c]:.3f} vs true {true_val:.3f}"


def test_mmm_contribution_decomposition_adds_up(mmm_scenario, mmm_fit) -> None:  # type: ignore[no-untyped-def]
    reconstructed = (
        mmm_fit.base
        + mmm_fit.dow_effect[mmm_scenario.day_of_week]
        + mmm_fit.contribution.sum(axis=1)
    )
    assert np.allclose(reconstructed, mmm_fit.fitted, atol=1e-6)


@pytest.fixture(scope="module")
def mmm_draws(mmm_scenario, mmm_fit) -> MmmDraws:  # type: ignore[no-untyped-def]
    return bootstrap_mmm(
        mmm_fit,
        mmm_scenario.spend,
        mmm_scenario.revenue,
        mmm_scenario.day_of_week,
        n_boot=100,
    )


def test_mmm_intervals_hold_the_truth(mmm_scenario, mmm_fit, mmm_draws) -> None:  # type: ignore[no-untyped-def]
    """Each round refits the curve shapes too, so the interval includes the
    uncertainty about them. Holding the shapes fixed gives intervals that look
    better and hold the truth less often. How often is a question for many
    markets (test_many_seeds.py). On this one, social misses by 1%."""
    lower, upper = np.quantile(mmm_draws.roas, [0.025, 0.975], axis=0)
    estimated = mmm_fit.roas(mmm_scenario.spend)
    truth = mmm_scenario.true_roas
    assert ((lower <= truth) & (truth <= upper)).sum() >= 3
    assert (np.maximum(lower - truth, truth - upper) < 0.02 * truth).all()
    assert (upper - lower < estimated).all(), "uninformative interval"

    fixed = bootstrap_mmm(
        mmm_fit,
        mmm_scenario.spend,
        mmm_scenario.revenue,
        mmm_scenario.day_of_week,
        n_boot=100,
        refit_shapes=False,
    )
    fixed_lower, fixed_upper = np.quantile(fixed.roas, [0.025, 0.975], axis=0)
    assert (upper - lower).mean() > (fixed_upper - fixed_lower).mean()


def test_mmm_over_credits_when_spend_follows_demand() -> None:
    """The documented blind spot. Teams spend more when demand is high, and
    demand is not in the data. The model still fits well and reports too much
    return, which is why an MMM needs an experiment to anchor it."""
    market = mmm_market(demand_driven=True)
    fit = fit_mmm(market.spend, market.revenue, market.day_of_week, market.channels)
    video = market.channels.index("video")
    assert fit.r_squared > 0.85
    assert fit.roas(market.spend)[video] > 1.5 * market.true_roas[video]
    assert fit.contribution.sum() > 1.05 * market.true_contribution.sum()


# --- attribution ------------------------------------------------------------


@pytest.fixture(scope="module")
def journeys():  # type: ignore[no-untyped-def]
    return journey_paths()


def test_last_touch_over_credits_retargeting(journeys) -> None:  # type: ignore[no-untyped-def]
    credit = last_touch(journeys.paths, journeys.converted)
    truth = journeys.true_incremental["display"]
    assert credit["display"] > 3.0 * truth, (
        f"last-touch gives display {credit['display']:.0f} vs true {truth:.0f} — "
        "the harvesting trap should be dramatic"
    )


def test_markov_less_wrong_than_last_touch_on_display(journeys) -> None:  # type: ignore[no-untyped-def]
    lt = last_touch(journeys.paths, journeys.converted)
    mk = markov_removal(journeys.paths, journeys.converted, journeys.channels)
    truth = journeys.true_incremental["display"]
    assert abs(mk["display"] - truth) < abs(lt["display"] - truth)


def test_attribution_credits_sum_to_conversions(journeys) -> None:  # type: ignore[no-untyped-def]
    total = float(journeys.converted.sum())
    for credits in (
        last_touch(journeys.paths, journeys.converted),
        linear_touch(journeys.paths, journeys.converted),
        markov_removal(journeys.paths, journeys.converted, journeys.channels),
    ):
        assert sum(credits.values()) == pytest.approx(total, rel=1e-9)


def test_no_attribution_model_measures_incrementality(journeys) -> None:  # type: ignore[no-untyped-def]
    """The honest headline: even the best attribution model here is not an
    incrementality estimate. Every model over-credits display."""
    truth = journeys.true_incremental["display"]
    for model in (last_touch, linear_touch):
        assert model(journeys.paths, journeys.converted)["display"] > 1.5 * truth
    mk = markov_removal(journeys.paths, journeys.converted, journeys.channels)
    assert mk["display"] > 1.5 * truth


# --- LTV --------------------------------------------------------------------


def test_ltv_recovers_churn_hazards(truth: Truth, sim: SimOutput) -> None:
    observation_end = pd.Timestamp(truth.start_date) + pd.Timedelta(days=truth.horizon_days - 1)
    estimate = fit_geometric_ltv(sim.signups, sim.transactions, observation_end)
    basic = estimate.plan("basic")
    pro = estimate.plan("pro")
    assert abs(basic.monthly_churn - truth.monthly_hazard_basic) < 0.015
    assert abs(pro.monthly_churn - truth.monthly_hazard_pro) < 0.010
    assert pro.ltv > basic.ltv  # higher price AND lower churn
    assert basic.ltv == pytest.approx(basic.monthly_price / basic.monthly_churn, rel=1e-9)


def test_ltv_by_channel_is_complete(truth: Truth, sim: SimOutput) -> None:
    observation_end = pd.Timestamp(truth.start_date) + pd.Timedelta(days=truth.horizon_days - 1)
    estimate = fit_geometric_ltv(sim.signups, sim.transactions, observation_end)
    expected = {"search", "social", "display", "video", "organic"}
    assert set(estimate.by_channel["channel"]) == expected
    assert (estimate.by_channel["avg_ltv"] > 0).all()


# --- budget optimizer -------------------------------------------------------


RESPONSES = (
    ChannelResponse("search", beta=4000.0, decay=0.2, half_sat=900.0),
    ChannelResponse("social", beta=2500.0, decay=0.5, half_sat=600.0),
    ChannelResponse("display", beta=1200.0, decay=0.7, half_sat=400.0),
    ChannelResponse("video", beta=800.0, decay=0.4, half_sat=300.0),
)


def test_optimizer_exhausts_budget() -> None:
    allocation = optimal_allocation(RESPONSES, total_daily_budget=1800.0)
    assert float(allocation.daily_spend.sum()) == pytest.approx(1800.0, rel=1e-9)
    assert (allocation.daily_spend >= 0).all()


def test_optimizer_equalizes_marginal_returns() -> None:
    allocation = optimal_allocation(RESPONSES, total_daily_budget=1800.0)
    marginals = [
        r.marginal(float(s))
        for r, s in zip(RESPONSES, allocation.daily_spend, strict=True)
        if s > 1e-6
    ]
    assert max(marginals) - min(marginals) < 0.01 * max(marginals)


def test_optimizer_beats_proportional_and_uniform() -> None:
    budget = 1800.0
    allocation = optimal_allocation(RESPONSES, total_daily_budget=budget)

    def revenue_of(spends: list[float]) -> float:
        return sum(r.revenue(s) for r, s in zip(RESPONSES, spends, strict=True))

    uniform = [budget / 4] * 4
    assert allocation.expected_daily_revenue > revenue_of(uniform)
    historical = [800.0, 500.0, 300.0, 200.0]  # the sim's static plan
    assert allocation.expected_daily_revenue > revenue_of(historical)


def _curves(beta, decay, half_sat, channels) -> tuple[ChannelResponse, ...]:  # type: ignore[no-untyped-def]
    return tuple(
        ChannelResponse(name, float(b), float(d), float(h))
        for name, b, d, h in zip(channels, beta, decay, half_sat, strict=True)
    )


def test_reallocation_gain_is_corrected_for_optimism(
    mmm_scenario: MmmScenario, mmm_fit: MmmFit, mmm_draws: MmmDraws
) -> None:
    """The plan is chosen on noisy curves, so the gain they promise is too
    high. The bootstrap has to take part of it back, and the range has to
    include what the plan really earns on the true curves."""
    names = mmm_scenario.channels
    fitted = _curves(mmm_fit.beta, mmm_fit.decay, mmm_fit.half_sat, names)
    truth = _curves(
        mmm_scenario.true_beta, mmm_scenario.true_decay, mmm_scenario.true_half_sat, names
    )
    draws = tuple(
        _curves(b, d, h, names)
        for b, d, h in zip(mmm_draws.beta, mmm_draws.decay, mmm_draws.half_sat, strict=True)
    )
    current = mmm_scenario.spend.mean(axis=0)
    budget = float(current.sum())
    gain = reallocation_gain(fitted, draws, current, budget)
    plan = optimal_allocation(fitted, budget).daily_spend
    real = revenue_of(truth, plan) - revenue_of(truth, current)
    best = revenue_of(truth, optimal_allocation(truth, budget).daily_spend) - revenue_of(
        truth, current
    )
    assert real <= best + 1e-6
    assert gain.claimed > best, "the fitted curves promise more than the best possible plan earns"
    assert gain.corrected < gain.claimed
    assert gain.low < gain.corrected < gain.high


def test_mix_at_total_keeps_the_shares() -> None:
    current = np.array([800.0, 500.0, 300.0, 200.0])
    scaled = mix_at_total(current, 3600.0)
    assert np.allclose(scaled, 2 * current)
    with pytest.raises(ValueError, match="non-negative"):
        mix_at_total(np.zeros(4), 100.0)


def test_optimizer_matches_brute_force_on_two_channels() -> None:
    two = RESPONSES[:2]
    budget = 1000.0
    allocation = optimal_allocation(two, total_daily_budget=budget)
    grid = np.linspace(0.0, budget, 2001)
    best = max(two[0].revenue(float(s)) + two[1].revenue(float(budget - s)) for s in grid)
    assert allocation.expected_daily_revenue == pytest.approx(best, rel=1e-4)
