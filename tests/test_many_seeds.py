"""The recovery claims, repeated over many fresh seeds.

The other gates score one fixed seed each. That keeps CI fast and repeatable,
but one seed can be lucky: a gate that passes on it may fail on every second
new one. These checks state how often each method works, with bars set a few
standard errors away from the measured rates. The nightly workflow runs them.
"""

from __future__ import annotations

import numpy as np
import pytest

from growth_lab.causal import (
    AssumptionViolation,
    diff_in_diff,
    ipw_ate,
    sharp_rdd,
    two_stage_least_squares,
)
from growth_lab.forecasting import HoltWinters, rolling_origin_backtest
from growth_lab.marketing import (
    ChannelResponse,
    bootstrap_mmm,
    fit_mmm,
    optimal_allocation,
    reallocation_gain,
    revenue_of,
)
from growth_lab.simulator.scenarios import (
    daily_series,
    geo_rollout,
    mmm_market,
    price_instrument,
    promo_email,
    spend_threshold,
)

pytestmark = pytest.mark.nightly

SEEDS = range(10_000, 10_300)
Z = 1.96


def _covers(estimate: float, se: float, truth: float) -> bool:
    return abs(estimate - truth) <= Z * se


def test_did_coverage_and_refusals() -> None:
    covered, refused = [], 0
    for seed in SEEDS:
        scenario = geo_rollout(seed=seed)
        try:
            result = diff_in_diff(scenario.panel)
        except AssumptionViolation:
            refused += 1  # a 5% placebo refuses about 5% of sound panels
            continue
        covered.append(result.ci_low <= scenario.true_att <= result.ci_high)
    assert refused / len(SEEDS) < 0.11
    assert np.mean(covered) > 0.89


def test_did_placebo_misses_small_trends_but_the_result_says_so() -> None:
    """The placebo alone is weak. What has to hold is that a result with no
    real effect is not reported as robust."""
    robust = 0
    for seed in SEEDS:
        try:
            robust += diff_in_diff(geo_rollout(seed=seed, effect=0.0).panel).robust_to_pretrend
        except AssumptionViolation:
            continue
    assert robust / len(SEEDS) < 0.05


def test_rdd_iv_and_ipw_cover_the_truth() -> None:
    rdd, iv, ipw = [], [], []
    for seed in SEEDS:
        score = spend_threshold(seed=seed)
        jump = sharp_rdd(score.running, score.outcome, score.cutoff)
        rdd.append(_covers(jump.effect, jump.se, score.true_effect))
        price = price_instrument(seed=seed)
        slope = two_stage_least_squares(price.instrument, price.price, price.demand)
        iv.append(_covers(slope.estimate, slope.se, price.true_price_coefficient))
        promo = promo_email(seed=seed)
        lift = ipw_ate(promo.covariates, promo.treated, promo.outcome)
        ipw.append(_covers(lift.ate, lift.se, promo.true_ate))
    for name, hits in (("rdd", rdd), ("iv", iv), ("ipw", ipw)):
        assert np.mean(hits) > 0.89, f"{name} intervals hold the truth {np.mean(hits):.1%}"


@pytest.mark.parametrize("n", [8_000, 200_000])
def test_rdd_density_check_refuses_only_manipulated_data(n: int) -> None:
    refused = {False: 0, True: 0}
    for manipulated in refused:
        for seed in range(100):
            scenario = spend_threshold(seed=seed, n=n, manipulated=manipulated)
            try:
                sharp_rdd(scenario.running, scenario.outcome, scenario.cutoff)
            except AssumptionViolation:
                refused[manipulated] += 1
    assert refused[False] <= 3
    assert refused[True] >= 97


def test_holt_winters_on_many_series() -> None:
    results = [
        rolling_origin_backtest(HoltWinters(), daily_series(seed=seed).total, 400, 14)
        for seed in range(2000, 2030)
    ]
    ratios = np.array([r.relative_mae for r in results])
    assert ratios.mean() < 0.88
    assert (ratios < 1.0).mean() > 0.85
    assert 0.72 < np.mean([r.band_coverage for r in results]) < 0.88


def test_mmm_intervals_and_planner_gain() -> None:
    """Refitting the curve shapes is what makes the intervals honest, and the
    corrected planner gain has to be closer to the real gain than the claim."""
    hits: dict[bool, list[bool]] = {True: [], False: []}
    claimed, corrected, real, inside = [], [], [], []
    for seed in range(3000, 3024):
        market = mmm_market(seed=seed)
        data = (market.spend, market.revenue, market.day_of_week)
        fit = fit_mmm(*data, market.channels)
        for refit in hits:
            draws = bootstrap_mmm(fit, *data, n_boot=100, refit_shapes=refit)
            low, high = np.quantile(draws.roas, [0.025, 0.975], axis=0)
            hits[refit].extend(((low <= market.true_roas) & (market.true_roas <= high)).tolist())
            if refit:
                rounds = tuple(
                    _curves(market.channels, *shapes)
                    for shapes in zip(draws.beta, draws.decay, draws.half_sat, strict=True)
                )
        curves = _curves(market.channels, fit.beta, fit.decay, fit.half_sat)
        truth = _curves(market.channels, market.true_beta, market.true_decay, market.true_half_sat)
        current = market.spend.mean(axis=0)
        gain = reallocation_gain(curves, rounds, current, float(current.sum()))
        plan = optimal_allocation(curves, float(current.sum())).daily_spend
        earned = revenue_of(truth, plan) - revenue_of(truth, current)
        claimed.append(gain.claimed)
        corrected.append(gain.corrected)
        real.append(earned)
        inside.append(gain.low <= earned <= gain.high)
    assert np.mean(hits[True]) > 0.86, f"coverage {np.mean(hits[True]):.1%}"
    assert np.mean(hits[False]) < np.mean(hits[True])
    assert np.mean(claimed) > np.mean(real), "the winner's curse vanished; check the scenario"
    assert abs(np.mean(corrected) - np.mean(real)) < abs(np.mean(claimed) - np.mean(real))
    assert np.mean(inside) > 0.65


def _curves(
    channels: tuple[str, ...],
    beta: np.typing.NDArray[np.float64],
    decay: np.typing.NDArray[np.float64],
    half_sat: np.typing.NDArray[np.float64],
) -> tuple[ChannelResponse, ...]:
    return tuple(
        ChannelResponse(name, float(b), float(d), float(h))
        for name, b, d, h in zip(channels, beta, decay, half_sat, strict=True)
    )
