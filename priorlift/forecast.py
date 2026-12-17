"""How well a fitted model predicts weeks it has not seen.

The spend in those weeks is given, as it is when a plan is being forecast. Conversions
are not. Predictions carry all four sources of uncertainty: the parameters, a shared
shock for each new week, each geo's leftover error dying out, and fresh noise.
"""

from __future__ import annotations

import arviz as az
import numpy as np

from priorlift.simulate import Array
from priorlift.store import Observed


def predict(trace: az.InferenceData, data: Observed, seed: int = 0) -> Array:
    """Draws of conversions per 100k for the held-out weeks: draw by geo by week."""
    rng = np.random.default_rng(seed)
    post = trace["posterior"].stack(sample=("chain", "draw"))
    outlook = post["outlook"].transpose("sample", "geo", "outlook_week").to_numpy()
    noise = post["noise"].to_numpy()[:, None]
    memory = post["noise_memory"].to_numpy()[:, None]

    last = int(np.flatnonzero(data.holdout[0])[0]) - 1
    known = data.training[:, last]
    stationary = noise / np.sqrt(1 - memory**2) * rng.standard_normal(outlook.shape[:2])
    error = np.where(known, data.conversions[:, last] - outlook[:, :, 0], stationary)
    draws = np.empty((outlook.shape[0], outlook.shape[1], outlook.shape[2] - 1))
    for step in range(draws.shape[2]):
        error = memory * error + noise * rng.standard_normal(error.shape)
        draws[:, :, step] = outlook[:, :, step + 1] + error
    return draws


def last_year(data: Observed) -> Array:
    """Baseline: the same week a year earlier, scaled by the latest year-on-year change."""
    weeks = np.flatnonzero(data.holdout[0])
    recent = np.arange(weeks[0] - 13, weeks[0])
    used = data.training[:, recent]
    now = (data.conversions[:, recent] * used).sum()
    then = (data.conversions[:, recent - 52] * used).sum()
    return np.asarray(data.conversions[:, weeks - 52] * now / then)


def score(trace: az.InferenceData, data: Observed) -> dict[str, float]:
    weeks = np.flatnonzero(data.holdout[0])
    actual = data.conversions[:, weeks]
    draws = predict(trace, data)
    people = data.population[:, None]

    def miss(guess: Array, truth: Array) -> float:
        return float(np.mean(np.abs(guess - truth) / truth))

    national = (actual * people).sum(axis=0)
    national_draws = (draws * people).sum(axis=1)
    low, high = np.quantile(draws, [0.05, 0.95], axis=0)
    baseline = last_year(data)
    return {
        "geo_week_mape": miss(draws.mean(axis=0), actual),
        "national_week_mape": miss(national_draws.mean(axis=0), national),
        "coverage_90": float(np.mean((actual >= low) & (actual <= high))),
        "last_year_geo_week_mape": miss(baseline, actual),
        "last_year_national_week_mape": miss((baseline * people).sum(axis=0), national),
    }
