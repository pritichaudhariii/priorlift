"""Geo holdouts read with a synthetic control, and turned into priors.

Each tested channel goes dark in its own cell of geos for ten weeks and then comes back.
The untested geos are weighted into a stand-in for what the cell would have done. The
readout covers the dark weeks and six more, because advertising that stops keeps working
for a while and advertising that restarts takes a while to work again.
"""

from __future__ import annotations

import logging
import warnings
from dataclasses import asdict, dataclass

import causalpy as cp
import numpy as np
import pandas as pd
from scipy import stats

from priorlift.model import RoiPrior
from priorlift.simulate import CHANNELS, PLANNED, Array, Draws, Panel, World, draw, run
from priorlift.store import Observed

DARK_WEEKS = 10
CELL_SIZE = 5


@dataclass(frozen=True)
class Readout:
    """What a holdout says a channel returns, with the two error estimates behind it."""

    channel: str
    roi: float
    posterior_se: float
    placebo_se: float
    withheld: float

    @property
    def se(self) -> float:
        return max(self.posterior_se, self.placebo_se)

    def to_dict(self) -> dict[str, float | str]:
        return {**asdict(self), "se": self.se}


def assign_cells(world: World) -> dict[str, list[int]]:
    """Randomly give each channel its own geos; the rest stay untouched as donors."""
    order = np.random.default_rng([world.seed, 1]).permutation(world.geos)
    return {
        c: sorted(int(g) for g in order[i * CELL_SIZE : (i + 1) * CELL_SIZE])
        for i, c in enumerate(CHANNELS)
    }


def run_with_tests(world: World, cells: dict[str, list[int]], draws: Draws | None = None) -> Panel:
    draws = draws or draw(world)
    dark = slice(world.test_period.start, world.test_period.start + DARK_WEEKS)
    planned = {c: draws.planned_spend[c].copy() for c in PLANNED}
    search_scale = np.ones_like(draws.organic)
    for channel, members in cells.items():
        target = search_scale if channel == "search" else planned[channel]
        target[members, dark] = 0.0
    return run(world, draws, planned_spend=planned, search_scale=search_scale)


def _cell_series(data: Observed, values: Array, members: list[int]) -> Array:
    people = data.population[members]
    return np.asarray((values[members] * people[:, None]).sum(axis=0) / people.sum())


def _frame(data: Observed, members: list[int], donors: list[int], before: slice) -> pd.DataFrame:
    """Weekly conversions, each series divided by its own level before the test."""
    columns = {f"donor_{g}": data.conversions[g] for g in donors}
    columns["cell"] = _cell_series(data, data.conversions, members)
    frame = pd.DataFrame(columns)
    return frame / frame.iloc[before].mean()


def _placebo_errors(data: Observed, test: slice) -> Array:
    """Mean weekly error of the same estimator in windows where nothing was switched off."""
    donors = _donors(data)
    length = test.stop - test.start
    errors = []
    for members in data.test_cell.values():
        for end in range(test.start, test.start // 2, -length):
            before = slice(0, end - length)
            frame = _frame(data, members, donors, before).iloc[:end]
            result = cp.SyntheticControl(
                frame,
                end - length,
                control_units=[c for c in frame if c != "cell"],
                treated_units=["cell"],
                model=cp.skl_models.WeightedProportion(),
            )
            errors.append(float(np.mean(np.asarray(result.post_impact))))
    return np.array(errors)


def _donors(data: Observed) -> list[int]:
    tested = {g for members in data.test_cell.values() for g in members}
    return [g for g in range(len(data.population)) if g not in tested]


def read_tests(
    data: Observed, world: World, *, draws: int = 1000, seed: int = 1
) -> dict[str, Readout]:
    logging.getLogger("pymc").setLevel(logging.ERROR)
    test = world.test_period
    before, weeks = slice(0, test.start), test.stop - test.start
    dark = slice(test.start, test.start + DARK_WEEKS)
    donors = _donors(data)
    out: dict[str, Readout] = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        placebo = float(np.sqrt(np.mean(_placebo_errors(data, test) ** 2)))
        for channel, members in data.test_cell.items():
            frame = _frame(data, members, donors, before).iloc[: test.stop]
            result = cp.SyntheticControl(
                frame,
                test.start,
                control_units=[c for c in frame if c != "cell"],
                treated_units=["cell"],
                model=cp.pymc_models.WeightedSumFitter(
                    sample_kwargs={
                        "draws": draws,
                        "chains": 4,
                        "random_seed": seed,
                        "target_accept": 0.95,
                        "progressbar": False,
                    }
                ),
            )
            # Impact is actual minus counterfactual, so a loss is negative.
            impact = np.asarray(
                result.post_impact.stack(draw_=("chain", "draw")).transpose("draw_", ...)
            ).reshape(-1, weeks)
            level = _cell_series(data, data.conversions, members)[before].mean()
            spend = data.spend[channel]
            share = _cell_series(data, spend, members)[before].mean()
            donor_spend = _cell_series(data, spend, donors)
            withheld = float((donor_spend[dark] / donor_spend[before].mean() * share).sum())
            dollars = world.value_per_conversion * level / withheld
            out[channel] = Readout(
                channel=channel,
                roi=float(-impact.sum(axis=1).mean() * dollars),
                posterior_se=float(impact.sum(axis=1).std() * dollars),
                placebo_se=placebo * weeks * dollars,
                withheld=withheld * float(data.population[members].sum()),
            )
    return out


def to_prior(roi: float, se: float) -> RoiPrior:
    """The log-normal with the same mean and sd as the readout, given it cannot be negative."""
    positive = stats.truncnorm(-roi / se, np.inf, loc=roi, scale=se)
    ratio = positive.std() / positive.mean()
    return RoiPrior(
        median=float(positive.mean() / np.sqrt(1 + ratio**2)),
        log_sd=float(np.sqrt(np.log1p(ratio**2))),
    )


def priors(readouts: dict[str, Readout]) -> dict[str, RoiPrior]:
    return {c: to_prior(r.roi, r.se) for c, r in readouts.items()}
