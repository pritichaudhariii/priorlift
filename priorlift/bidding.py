"""Choosing a search bid while the price of clicks moves.

Search slots are sold in a ranked auction: bidders are ordered by bid, higher slots get
more clicks, and each winner pays the bid below theirs. Bidding your value is not optimal
there, so when competitors' bids move, the best bid moves too. (In a one-slot second-price
auction it would not, and a price shock would test nothing.)

A daily budget matters as much as the auction. With money to spare the best bid sits in
much the same place whatever rivals do. With a fixed budget, which is what an allocator
hands the search team, the best bid is roughly the lowest that still spends it, and that
moves with every price change. Both cases are run.

The policies see only their own profit at the end of each day, and are not told that
prices changed. Profit can be scored from conversions, which are rare and noisy, or from
clicks at a known value per click, which is steadier. Both are run.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Literal

import numpy as np

from priorlift.simulate import Array

SLOT_CLICKS = np.array([0.30, 0.16, 0.09, 0.05])
RIVALS = 6


@dataclass(frozen=True)
class Auctions:
    bids: Array = field(default_factory=lambda: np.round(np.geomspace(0.6, 6.0, 9), 2))
    value_per_click: float = 4.0
    conversion_rate: float = 0.05
    searches_per_day: int = 4000
    days: int = 365
    daily_budget: float | None = 600.0
    learn_from: Literal["clicks", "conversions"] = "clicks"
    price_levels: tuple[float, ...] = (1.0, 0.6, 1.5, 2.0)
    """Competitors' bids relative to normal. The first is normal, the rest are shocks."""

    def daily_profit(self, samples: int = 200_000, seed: int = 0) -> tuple[Array, Array]:
        """Mean and sd of a day's profit, price level by bid."""
        rng = np.random.default_rng(seed)
        rivals = np.sort(rng.lognormal(np.log(1.35), 0.5, (samples, RIVALS)), axis=1)[:, ::-1]
        clicks = np.append(SLOT_CLICKS, 0.0)
        mean = np.empty((len(self.price_levels), len(self.bids)))
        sd = np.empty_like(mean)
        worth = self.value_per_click
        if self.learn_from == "conversions":
            worth /= self.conversion_rate
        for i, level in enumerate(self.price_levels):
            prices = np.column_stack([rivals * level, np.zeros(samples)])
            for j, bid in enumerate(self.bids):
                rank = (prices[:, :RIVALS] > bid).sum(axis=1)
                rate = clicks[np.minimum(rank, len(SLOT_CLICKS))]
                price = np.take_along_axis(prices, rank[:, None], axis=1)[:, 0]
                profit = rate * (self.value_per_click - price)
                # Second moment of one search: a click, then maybe a conversion.
                p = self.conversion_rate if self.learn_from == "conversions" else 1.0
                second = rate * (p * (worth - price) ** 2 + (1 - p) * price**2)
                entered = float(self.searches_per_day)
                if self.daily_budget is not None:
                    cost = float((rate * price).mean())
                    entered = min(entered, self.daily_budget / max(cost, 1e-12))
                mean[i, j] = entered * profit.mean()
                sd[i, j] = np.sqrt(entered * (second.mean() - profit.mean() ** 2))
        return mean, sd


def price_path(auctions: Auctions, rng: np.random.Generator) -> np.ndarray:
    """Normal prices broken by three shocks of one to two months, at random times."""
    path = np.zeros(auctions.days, dtype=int)
    third = auctions.days // 3
    for start in range(0, 3 * third, third):
        length = int(rng.integers(30, 61))
        first = (
            start + int(rng.integers(20, third - length + 1)) if length < third - 20 else start + 20
        )
        path[first : first + length] = rng.integers(1, len(auctions.price_levels))
    return path


@dataclass(frozen=True)
class Policy:
    """Gaussian Thompson sampling over bids.

    ``memory`` below one forgets old days geometrically. ``price_aware`` keeps separate
    beliefs for each price level and acts on the level paid yesterday, so it is a day
    late whenever prices move.
    """

    memory: float = 1.0
    price_aware: bool = False


def thompson(
    profit: Array, sd: Array, path: np.ndarray, rng: np.random.Generator, policy: Policy
) -> Array:
    """The expected profit of the bid chosen each day."""
    levels, arms = profit.shape
    noise = float(sd[0].mean())
    scale = float(np.abs(profit[0]).max())
    weight = np.zeros((levels if policy.price_aware else 1, arms))
    total = np.zeros_like(weight)
    earned = np.empty(len(path))
    seen = 0
    for day, level in enumerate(path):
        precision = weight[seen] / noise**2 + 1.0 / scale**2
        sample = rng.normal(total[seen] / noise**2 / precision, 1.0 / np.sqrt(precision))
        arm = int(sample.argmax())
        reward = rng.normal(profit[level, arm], sd[level, arm])
        seen = int(level) if policy.price_aware else 0
        weight *= policy.memory
        total *= policy.memory
        weight[seen, arm] += 1.0
        total[seen, arm] += reward
        earned[day] = profit[level, arm]
    return earned


POLICIES = {
    "thompson": Policy(),
    "thompson_forgetting": Policy(memory=0.95),
    "thompson_price_aware": Policy(price_aware=True),
}


def compare(auctions: Auctions, years: int = 300, seed: int = 0) -> dict[str, object]:
    """Yearly profit of each policy as a share of always knowing the best bid.

    The fixed bid is the best one at normal prices, chosen with full knowledge of them, so
    it is a stronger opponent than most fixed bids in use.
    """
    profit, sd = auctions.daily_profit()
    usual = int(profit[0].argmax())
    shocks: dict[str, list[float]] = {"fixed_bid": [], **{k: [] for k in POLICIES}}
    calm: dict[str, list[float]] = {k: [] for k in shocks}
    for year in range(years):
        rng = np.random.default_rng([seed, year])
        path = price_path(auctions, rng)
        for target, days in ((shocks, path), (calm, np.zeros_like(path))):
            best = profit[days].max(axis=1).sum()
            target["fixed_bid"].append(float(profit[days, usual].sum() / best))
            for name, policy in POLICIES.items():
                target[name].append(float(thompson(profit, sd, days, rng, policy).sum() / best))

    def describe(values: dict[str, list[float]]) -> dict[str, dict[str, float]]:
        fixed = np.array(values["fixed_bid"])
        return {
            k: {
                "mean": float(np.mean(v)),
                "se": float(np.std(v) / np.sqrt(len(v))),
                "beats_fixed": float((np.array(v) > fixed).mean()),
            }
            for k, v in values.items()
        }

    levels = [str(level) for level in auctions.price_levels]
    return {
        "best_bid": {
            k: float(auctions.bids[int(r.argmax())]) for k, r in zip(levels, profit, strict=True)
        },
        "fixed_bid_share": {
            k: float(r[usual] / r.max()) for k, r in zip(levels, profit, strict=True)
        },
        "with_shocks": describe(shocks),
        "without_shocks": describe(calm),
        "years": years,
    }


def experiment(years: int = 300) -> dict[str, dict[str, object]]:
    budgeted = Auctions()
    return {
        "budget_learning_from_clicks": compare(budgeted, years),
        "budget_learning_from_conversions": compare(
            replace(budgeted, learn_from="conversions"), years
        ),
        "no_budget_learning_from_clicks": compare(replace(budgeted, daily_budget=None), years),
    }
