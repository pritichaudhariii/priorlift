"""From response curves to a budget, and from the budget back to the simulator.

The same weekly total is split between channels on a one-point grid, each channel kept
between half and one and a half times its current spend. The model picks the split with
the highest expected value; the simulator then says what that split really earns.
"""

from __future__ import annotations

from dataclasses import dataclass

import arviz as az
import numpy as np

from priorlift.model import Scales
from priorlift.simulate import CHANNELS, Array, World, draw, run, value
from priorlift.store import Observed

LOWER, UPPER, STEP = 0.5, 1.5, 0.01


@dataclass(frozen=True)
class Plan:
    """Weekly spend per 100k people by channel, with what the model expects of it."""

    spend: Array
    predicted_gain: float
    predicted_interval: tuple[float, float]
    chance_of_gain: float

    @property
    def shares(self) -> Array:
        return np.asarray(self.spend / self.spend.sum())


def splits(current: Array) -> Array:
    """Every admissible split of the current total. The current split comes first."""
    total = current.sum()
    grid = np.arange(0.0, 1.0 + STEP / 2, STEP)
    first, second = np.meshgrid(grid, grid, indexing="ij")
    shares = np.column_stack([first.ravel(), second.ravel(), 1.0 - first.ravel() - second.ravel()])
    spend = shares * total
    ok = np.all((spend >= LOWER * current - 1e-9) & (spend <= UPPER * current + 1e-9), axis=1)
    return np.vstack([current, spend[ok]])


def predicted_value(trace: az.InferenceData, data: Observed, scales: Scales, plans: Array) -> Array:
    """Weekly dollars from paid media, draw by plan, with spend held level for good."""
    post = trace["posterior"].stack(sample=("chain", "draw"))
    coefficient = post["coefficient"].transpose("sample", "channel").to_numpy()
    steepness = post["steepness"].transpose("sample", "channel").to_numpy()
    geo_scale = post["geo_scale"].transpose("sample", "geo", "channel").to_numpy()
    reach = np.einsum("sgc,g->sc", geo_scale, data.population)
    out = np.zeros((len(coefficient), len(plans)))
    for c in range(len(CHANNELS)):
        decay = np.exp(-steepness[:, c, None] * plans[None, :, c] / scales.spend[c])
        out += (coefficient[:, c] * reach[:, c])[:, None] * (1 - decay) / (1 + decay)
    return out * scales.value


def allocate(trace: az.InferenceData, data: Observed, scales: Scales) -> Plan:
    plans = splits(scales.spend)
    worth = predicted_value(trace, data, scales, plans)
    best = int(worth.mean(axis=0).argmax())
    gain = worth[:, best] - worth[:, 0]
    low, high = np.quantile(gain, [0.05, 0.95])
    return Plan(
        spend=plans[best],
        predicted_gain=float(gain.mean()),
        predicted_interval=(float(low), float(high)),
        chance_of_gain=float((gain > 0).mean()),
    )


class Market:
    """The simulator asked one question: what does this split earn per week, in dollars?"""

    def __init__(self, world: World) -> None:
        self.world = world
        self.draws = draw(world)

    def weekly_value(self, spend: Array) -> float:
        level = {
            c: np.full_like(self.draws.organic, s) for c, s in zip(CHANNELS, spend, strict=True)
        }
        panel = run(
            self.world,
            self.draws,
            planned_spend={"brand": level["brand"], "social": level["social"]},
            search_spend=level["search"],
        )
        # The first weeks are carryover building up from nothing.
        settled = slice(20, None)
        return value(self.world, panel, settled) / (self.world.weeks - 20)

    def best(self, current: Array) -> Array:
        plans = splits(current)
        return np.asarray(plans[int(np.argmax([self.weekly_value(p) for p in plans]))])
