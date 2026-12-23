"""Budget allocation over fitted MMM response curves.

At steady state a channel's adstocked spend is s / (1 - decay), so expected
daily revenue is beta * sat(s / (1 - decay)). The curves are concave, so the
optimum equalizes marginal revenue across channels — found by bisecting the
shared marginal value (water-filling). No solver dependency, and optimality
is asserted, not assumed.

The gain of the best plan on fitted curves is optimistic: the optimizer picks
the channels whose curves came out too high (the winner's curse).
`reallocation_gain` measures that optimism on the bootstrap draws and takes it
off the claim.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]


@dataclass(frozen=True)
class ChannelResponse:
    name: str
    beta: float
    decay: float
    half_sat: float

    def __post_init__(self) -> None:
        if self.beta < 0 or not 0 <= self.decay < 1 or self.half_sat <= 0:
            raise ValueError(f"invalid response parameters for {self.name!r}")

    def revenue(self, daily_spend: float) -> float:
        a = daily_spend / (1.0 - self.decay)
        return self.beta * a / (a + self.half_sat)

    def marginal(self, daily_spend: float) -> float:
        g = 1.0 / (1.0 - self.decay)
        a = daily_spend * g
        return self.beta * g * self.half_sat / (a + self.half_sat) ** 2

    def spend_at_marginal(self, lam: float) -> float:
        """Spend at which marginal revenue equals `lam` (0 if never)."""
        g = 1.0 / (1.0 - self.decay)
        peak = self.beta * g / self.half_sat  # marginal at zero spend
        if lam >= peak:
            return 0.0
        a = math.sqrt(self.beta * g * self.half_sat / lam) - self.half_sat
        return a / g


@dataclass(frozen=True)
class Allocation:
    channels: tuple[str, ...]
    daily_spend: FloatArray
    expected_daily_revenue: float


def optimal_allocation(
    responses: tuple[ChannelResponse, ...],
    total_daily_budget: float,
    tol: float = 1e-9,
) -> Allocation:
    """Maximize steady-state revenue subject to the budget constraint."""
    if total_daily_budget <= 0:
        raise ValueError(f"budget must be positive: {total_daily_budget}")

    peak = max(r.marginal(0.0) for r in responses)
    lo, hi = 1e-12, peak  # lower lambda -> more total spend

    def spend_at(lam: float) -> FloatArray:
        return np.array([r.spend_at_marginal(lam) for r in responses])

    for _ in range(200):
        lam = math.sqrt(lo * hi)  # geometric bisection: lambda spans decades
        total = float(spend_at(lam).sum())
        if abs(total - total_daily_budget) < tol:
            break
        if total > total_daily_budget:
            lo = lam
        else:
            hi = lam
    spends = spend_at(lam)
    # exact budget: distribute any residual rounding proportionally
    if spends.sum() > 0:
        spends = spends * (total_daily_budget / spends.sum())
    revenue = float(sum(r.revenue(float(s)) for r, s in zip(responses, spends, strict=True)))
    return Allocation(
        channels=tuple(r.name for r in responses),
        daily_spend=spends,
        expected_daily_revenue=revenue,
    )


def mix_at_total(current: FloatArray, total_daily_budget: float) -> FloatArray:
    """Today's split between channels, scaled to another total."""
    total = float(current.sum())
    if total <= 0 or bool(np.any(current < 0)):
        raise ValueError("current spend must be non-negative with a positive total")
    scaled: FloatArray = current * (total_daily_budget / total)
    return scaled


def revenue_of(responses: tuple[ChannelResponse, ...], daily_spend: FloatArray) -> float:
    """Expected steady-state daily revenue of a spending plan."""
    return float(sum(r.revenue(float(s)) for r, s in zip(responses, daily_spend, strict=True)))


@dataclass(frozen=True)
class ReallocationGain:
    """Daily revenue gained by the recommended split over today's split at
    the same total budget."""

    claimed: float  # read off the fitted curves, optimistic
    corrected: float  # minus the average optimism of the bootstrap rounds
    low: float
    high: float
    level: float


def reallocation_gain(
    responses: tuple[ChannelResponse, ...],
    draws: tuple[tuple[ChannelResponse, ...], ...],
    current: FloatArray,
    total_daily_budget: float,
    level: float = 0.95,
) -> ReallocationGain:
    """Gain of the optimal split with the optimizer's own optimism removed.

    In each bootstrap round the fitted curves play the truth. The round's
    curves are optimized as if they were real, and the optimism is the gain
    they promise minus the gain their plan earns on the fitted curves.
    """
    if not draws:
        raise ValueError("at least one bootstrap draw is required")
    if not 0.0 < level < 1.0:
        raise ValueError(f"level must be between zero and one: {level}")
    mix = mix_at_total(current, total_daily_budget)

    def gain(curves: tuple[ChannelResponse, ...], plan: FloatArray) -> float:
        return revenue_of(curves, plan) - revenue_of(curves, mix)

    claimed = gain(responses, optimal_allocation(responses, total_daily_budget).daily_spend)
    optimism = np.empty(len(draws))
    for i, curves in enumerate(draws):
        plan = optimal_allocation(curves, total_daily_budget).daily_spend
        optimism[i] = gain(curves, plan) - gain(responses, plan)
    tail = (1.0 - level) / 2.0
    return ReallocationGain(
        claimed=claimed,
        corrected=claimed - float(optimism.mean()),
        low=claimed - float(np.quantile(optimism, 1.0 - tail)),
        high=claimed - float(np.quantile(optimism, tail)),
        level=level,
    )
