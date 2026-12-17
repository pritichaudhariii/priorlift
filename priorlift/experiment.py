"""One market, start to finish: tests, four models, a forecast check and a budget."""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

import arviz as az
import numpy as np

from priorlift import budget, forecast, geotest, model, store
from priorlift.simulate import CHANNELS, World, draw, run, true_roi, without_mediation

ARMS: dict[str, tuple[bool, bool]] = {
    "uncalibrated": (False, False),
    "lift_priors_only": (True, False),
    "capture_only": (False, True),
    "calibrated": (True, True),
}
"""Name to (uses lift priors, has the demand-capture term)."""


def observe(world: World, path: Path, *, tests: bool = True) -> store.Observed:
    cells = geotest.assign_cells(world) if tests else {}
    panel = geotest.run_with_tests(world, cells) if tests else run(world, draw(world))
    store.write(path, world, panel, cells)
    return store.read(path)


def returns(trace: az.InferenceData) -> dict[str, dict[str, float]]:
    draws = trace["posterior"]["roi"].stack(sample=("chain", "draw")).transpose("channel", "sample")
    out = {}
    for channel, values in zip(CHANNELS, draws.to_numpy(), strict=True):
        low, middle, high = np.quantile(values, [0.05, 0.5, 0.95])
        out[channel] = {
            "mean": float(values.mean()),
            "median": float(middle),
            "low": float(low),
            "high": float(high),
        }
    return out


def extras(trace: az.InferenceData) -> dict[str, float]:
    names = ("noise", "noise_memory", "week_spread", "captured_demand", "captured_spread")
    post = trace["posterior"]
    return {n: float(post[n].mean()) for n in names if n in post}


def simulate_market(
    world: World, *, draws: int = 1000, tune: int = 1000, arms: tuple[str, ...] = tuple(ARMS)
) -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as folder:
        data = observe(world, Path(folder) / "market.duckdb")
        unlinked_world = without_mediation(world)
        unlinked = observe(unlinked_world, Path(folder) / "unlinked.duckdb")

    readouts = geotest.read_tests(data, world, draws=draws)
    lift = geotest.priors(readouts)
    scales = model.Scales.of(data, world.value_per_conversion)
    market = budget.Market(world)
    now = market.weekly_value(scales.spend)
    best = market.best(scales.spend)

    fits: dict[str, Any] = {}
    for name in arms:
        use_lift, capture = ARMS[name]
        trace = model.fit(
            data,
            world.value_per_conversion,
            lift if use_lift else model.UNCALIBRATED,
            capture=capture,
            draws=draws,
            tune=tune,
            seed=world.seed,
        )
        plan = budget.allocate(trace, data, scales)
        fits[name] = {
            "roi": returns(trace),
            "parameters": extras(trace),
            "diagnostics": model.diagnostics(trace),
            "forecast": forecast.score(trace, data),
            "plan": {
                "shares": dict(zip(CHANNELS, plan.shares.tolist(), strict=True)),
                "predicted_weekly_gain": plan.predicted_gain,
                "predicted_interval": list(plan.predicted_interval),
                "chance_of_gain": plan.chance_of_gain,
                "true_weekly_gain": market.weekly_value(plan.spend) - now,
            },
        }
        print(world.seed, name, fits[name], flush=True)

    trace = model.fit(unlinked, world.value_per_conversion, draws=draws, tune=tune, seed=world.seed)
    return {
        "seed": world.seed,
        "truth": true_roi(world),
        "field_truth": true_roi(world, pin_search=False),
        "readouts": {c: r.to_dict() for c, r in readouts.items()},
        "priors": {c: {"median": p.median, "log_sd": p.log_sd} for c, p in lift.items()},
        "fits": fits,
        "without_mediation": {
            "truth": true_roi(unlinked_world),
            "roi": returns(trace),
            "diagnostics": model.diagnostics(trace),
        },
        "budget": {
            "current_shares": dict(
                zip(CHANNELS, (scales.spend / scales.spend.sum()).tolist(), strict=True)
            ),
            "best_shares": dict(zip(CHANNELS, (best / best.sum()).tolist(), strict=True)),
            "best_weekly_gain": market.weekly_value(best) - now,
            "weekly_media_spend": float((scales.spend * data.population.sum()).sum()),
        },
    }
