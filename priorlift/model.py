"""A geo-level Bayesian media mix model with return on spend as a parameter.

The usual parameterisation puts a prior on each channel's regression coefficient, which
nobody has an opinion about. Here the prior is on the channel's return on spend, and the
coefficient is solved from it:

    coefficient = roi * total spend / (value per conversion * total transformed spend)

so a geo test, which reports a return on spend, can be used as the prior directly.

The response family (logistic saturation) is not the one the simulator uses (Hill), and
the simulator's unobserved demand is not given to the model. A model that shares its
generator's equations would recover the truth for the wrong reason.

``capture`` adds one term: a same-week association between search spend and conversions
that is not caused by the spend. Search spend follows searches, so part of their joint
movement is demand arriving, and no amount of observational data says how large a part.
The likelihood pins down the sum of the two terms. The prior on search's return, which a
holdout supplies, decides the split.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import arviz as az
import numpy as np
import nutpie
import pymc as pm
import pytensor.tensor as pt
from pymc_marketing.mmm.transformers import geometric_adstock, logistic_saturation
from pytensor.xtensor.type import as_xtensor

from priorlift.simulate import CHANNELS, Array
from priorlift.store import Observed

CARRYOVER_WEEKS = 12


@dataclass(frozen=True)
class RoiPrior:
    """A log-normal prior on return on spend, described by its median and log-scale sd."""

    median: float
    log_sd: float

    def interval(self, z: float = 1.645) -> tuple[float, float]:
        return (
            float(self.median * np.exp(-z * self.log_sd)),
            float(self.median * np.exp(z * self.log_sd)),
        )


WEAK = RoiPrior(median=1.5, log_sd=1.0)
"""The same for every channel: 90% of its mass between 0.3 and 7.8 dollars per dollar."""

UNCALIBRATED: dict[str, RoiPrior] = {c: WEAK for c in CHANNELS}


@dataclass(frozen=True)
class Scales:
    """Fixed from the training rows, reused when the model is asked about other spend."""

    outcome: float
    spend: Array
    value: float

    @staticmethod
    def of(data: Observed, value: float) -> Scales:
        people = np.broadcast_to(data.population[:, None], data.training.shape)
        weight = people * data.training
        mean = [float((data.spend[c] * weight).sum() / weight.sum()) for c in CHANNELS]
        outcome = float((data.conversions * weight).sum() / weight.sum())
        return Scales(outcome=outcome, spend=np.array(mean), value=value)


def controls(data: Observed) -> Array:
    """Trend, two yearly harmonics and email: geo by week by control."""
    t = np.arange(data.weeks)
    angle = 2 * np.pi * t / 52.18
    national = np.stack(
        [t / 104.0 - 0.5, np.sin(angle), np.cos(angle), np.sin(2 * angle), np.cos(2 * angle)]
    )
    geos = data.conversions.shape[0]
    wide = np.broadcast_to(national.T, (geos, data.weeks, len(national)))
    return np.concatenate([wide, data.email[:, :, None]], axis=2)


def search_deviation(data: Observed) -> Array:
    """How far search spend sits from the geo's usual, in conversions per 100k.

    Demand moves in percentages, so the spend that chases it is measured as a log ratio to
    the geo's own average, then scaled by the geo's average conversions. Weeks with search
    switched off say nothing about demand and are set to zero.
    """
    spend = data.spend["search"]
    live = spend > 0
    logs = np.log(np.where(live, spend, 1.0))
    used = live & data.training
    center = (logs * used).sum(axis=1) / used.sum(axis=1)
    level = (data.conversions * data.training).sum(axis=1) / data.training.sum(axis=1)
    return np.asarray(np.where(live, logs - center[:, None], 0.0) * level[:, None])


def build(
    data: Observed, value: float, roi: Mapping[str, RoiPrior], capture: bool = False
) -> pm.Model:
    scales = Scales.of(data, value)
    geos, weeks = data.conversions.shape
    spend = np.stack([data.spend[c] for c in CHANNELS], axis=2) / scales.spend
    people = data.population[:, None, None]
    rows = data.training
    outlook = np.arange(int(np.flatnonzero(data.holdout[0])[0]) - 1, weeks)
    weight = people * rows[:, :, None]
    spent = (spend * scales.spend * weight).sum(axis=(0, 1))

    coords = {
        "geo": np.arange(geos),
        "week": np.arange(weeks),
        "channel": list(CHANNELS),
        "outlook_week": outlook,
        "control": ["trend", "sin1", "cos1", "sin2", "cos2", "email"],
    }
    with pm.Model(coords=coords) as model:
        z = pm.Normal("z_roi", 0.0, 1.0, dims="channel")
        median = np.log([roi[c].median for c in CHANNELS])
        log_sd = np.array([roi[c].log_sd for c in CHANNELS])
        returns = pm.Deterministic("roi", pt.exp(median + log_sd * z), dims="channel")

        carryover = pm.Beta("carryover", 2.0, 2.5, dims="channel")
        steepness = pm.Gamma("steepness", alpha=4.0, beta=3.0, dims="channel")
        spread = pm.HalfNormal("effect_spread", 0.2, dims="channel")
        z_geo = pm.Normal("z_geo", 0.0, 1.0, dims=("geo", "channel"))
        # With the capture term, differences between geos in how conversions move with
        # search spend belong to it: the causal search curve is shared.
        varies = np.array([1.0, 1.0, 0.0 if capture else 1.0])
        geo_scale = pt.exp(spread * z_geo * varies)

        x = as_xtensor(spend, dims=("geo", "week", "channel"))
        alpha = as_xtensor(carryover, dims=("channel",))
        lam = as_xtensor(steepness, dims=("channel",))
        carried = geometric_adstock(x, alpha, l_max=CARRYOVER_WEEKS, dim="week", normalize=True)
        if capture:
            # Search is answered the week it is bought. Left free, its carryover becomes
            # another way to fit demand, and the posterior splits into separate modes.
            lasting = as_xtensor(np.array([1.0, 1.0, 0.0]), dims=("channel",))
            carried = carried * lasting + x * (1.0 - lasting)
        saturated = logistic_saturation(carried, lam)
        order = [saturated.dims.index(d) for d in ("geo", "week", "channel")]
        shape = saturated.values.dimshuffle(order)  # type: ignore[no-untyped-call]
        response = geo_scale[:, None, :] * shape
        coefficient = pm.Deterministic(
            "coefficient",
            returns * spent / (value * (response * weight).sum(axis=(0, 1))),
            dims="channel",
        )
        pm.Deterministic("geo_scale", geo_scale, dims=("geo", "channel"))
        media = (coefficient * response).sum(axis=2)

        # ``level`` is a geo's average conversions including what media adds, which two
        # years of weeks pin down without pooling. The level without media follows from
        # the returns, exactly.
        level = pm.Normal("level", 1.0, 0.5, dims="geo")
        from_media = (returns * scales.spend).sum() / (value * scales.outcome)
        geo_level = level - from_media
        effects = pm.Normal("control_effect", 0.0, 0.15, dims="control")
        base = geo_level[:, None] + (controls(data) * effects).sum(axis=2)

        # A week that is good everywhere is one observation, not thirty.
        week_spread = pm.HalfNormal("week_spread", 0.03)
        shocks = pm.Normal("z_week", 0.0, 1.0, dims="week")
        # Measured from their own average, so they cannot stand in for the level.
        week = week_spread * (shocks - shocks[: outlook[0] + 1].mean())

        mean = scales.outcome * (base + week[None, :]) + media
        if capture:
            # The data measures how conversions move with search spend, causal and captured
            # together. Sampling that total and deriving the captured part keeps the
            # sampler off a narrow ridge; the prior stays on the captured part, Normal(0, 0.3),
            # because the shift between them has unit Jacobian.
            search = CHANNELS.index("search")
            share = scales.spend[search] / (value * scales.outcome)
            slope = pm.Normal("search_slope", 0.0, 0.3)
            captured = pm.Deterministic("captured_demand", slope - 0.6 * share * returns[search])
            pm.Potential("captured_prior", (slope**2 - captured**2) / (2 * 0.3**2))
            captured_spread = pm.HalfNormal("captured_spread", 0.1)
            z_captured = pm.Normal("z_captured", 0.0, 1.0, dims="geo")
            by_geo = captured + captured_spread * z_captured
            mean = mean + by_geo[:, None] * search_deviation(data)

        # The last week before the holdout and the holdout itself, kept for forecasting.
        pm.Deterministic("outlook", mean[:, outlook], dims=("geo", "outlook_week"))

        # Demand that is high this week tends to be high next week, so each geo's error
        # carries over. Conditioning on last week's error leaves independent shocks.
        noise = pm.HalfNormal("noise", 0.15 * scales.outcome)
        memory = pm.Beta("noise_memory", 2.0, 2.0)
        error = data.conversions - mean
        g, w = np.nonzero(rows[:, 1:] & rows[:, :-1])
        pm.Normal(
            "first_week",
            mean[:, 0],
            noise / pt.sqrt(1 - memory**2),
            observed=data.conversions[:, 0],
        )
        pm.Normal(
            "conversions",
            mean[g, w + 1] + memory * error[g, w],
            noise,
            observed=data.conversions[g, w + 1],
        )
    return model


def fit(
    data: Observed,
    value: float,
    roi: Mapping[str, RoiPrior] = UNCALIBRATED,
    *,
    capture: bool = False,
    draws: int = 1000,
    tune: int = 1000,
    chains: int = 4,
    seed: int = 1,
    cores: int | None = None,
) -> az.InferenceData:
    compiled = nutpie.compile_pymc_model(build(data, value, roi, capture))
    trace: az.InferenceData = nutpie.sample(
        compiled,
        draws=draws,
        tune=tune,
        chains=chains,
        cores=cores,
        seed=seed,
        target_accept=0.95,
        progress_bar=False,
    )
    return trace


SAMPLED = (
    "roi",
    "carryover",
    "steepness",
    "effect_spread",
    "level",
    "control_effect",
    "week_spread",
    "noise",
    "noise_memory",
)


def diagnostics(trace: az.InferenceData) -> dict[str, float]:
    names = [n for n in (*SAMPLED, "captured_demand", "captured_spread") if n in trace["posterior"]]
    table = az.summary(trace, var_names=names, kind="diagnostics")
    return {
        "max_rhat": float(table["r_hat"].max()),
        "min_ess_bulk": float(table["ess_bulk"].min()),
        "min_ess_tail": float(table["ess_tail"].min()),
        "divergences": float(trace["sample_stats"]["diverging"].sum()),
    }
