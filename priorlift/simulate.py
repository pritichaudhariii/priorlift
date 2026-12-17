"""A marketing world with known channel effects.

Outcomes are conversions per 100,000 people, per geo, per week. The causal order is

    brand, social, email ──> demand ──> searches ──> paid search spend
                               │                          │
                               └──────> conversions <─────┘ (small)

Paid search is bought per click, so its spend follows search volume, and search volume
follows demand that other channels and the season created. A regression sees search
spend and conversions rise together and credits search. That is the bias this project
measures, and it is not added by hand anywhere: it falls out of the arrows above.

Every random draw is made before any channel acts, so two runs with the same seed
differ only in what was changed. True effects are differences between such runs.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace

import numpy as np
import numpy.typing as npt

Array = npt.NDArray[np.float64]

CHANNELS = ("brand", "social", "search")
PLANNED = ("brand", "social")


@dataclass(frozen=True)
class Response:
    """Geometric carryover followed by a Hill curve.

    ``top`` is the conversions per 100k people per week at full saturation, ``half`` the
    carried-over spend per 100k people that reaches half of it.
    """

    carryover: float
    half: float
    slope: float
    top: float


@dataclass(frozen=True)
class World:
    """Everything that defines a simulated market."""

    seed: int = 7
    geos: int = 30
    train_weeks: int = 104
    test_weeks: int = 16
    holdout_weeks: int = 13

    value_per_conversion: float = 80.0
    baseline: float = 100.0
    baseline_spread: float = 0.15
    demand_noise: float = 0.06
    demand_memory: float = 0.5

    brand: Response = field(default_factory=lambda: Response(0.65, 900.0, 1.3, 34.0))
    social: Response = field(default_factory=lambda: Response(0.30, 800.0, 1.2, 36.0))
    email_effect: float = 2.0
    effect_spread: float = 0.15

    brand_spend: float = 700.0
    social_spend: float = 600.0

    searches_per_conversion: float = 8.0
    click_share: float = 0.35
    cost_per_click: float = 1.35
    search_top: float = 0.022
    search_rate: float = 2.2
    """Conversions per paid search at share s: search_top * (1 - exp(-search_rate * s))."""

    media_creates_searches: bool = True
    """Off: searches follow organic demand only, so search spend cannot absorb the
    credit for demand that brand and social created."""

    @property
    def weeks(self) -> int:
        return self.train_weeks + self.test_weeks + self.holdout_weeks

    @property
    def test_period(self) -> slice:
        return slice(self.train_weeks, self.train_weeks + self.test_weeks)

    @property
    def holdout_period(self) -> slice:
        return slice(self.train_weeks + self.test_weeks, self.weeks)


@dataclass(frozen=True)
class Draws:
    """All randomness in a world, drawn once and shared by every counterfactual."""

    population: Array
    organic: Array
    planned_spend: Mapping[str, Array]
    email: Array
    click_share: Array
    cost_per_click: Array
    effect_scale: Mapping[str, Array]
    outcome_noise: Array


@dataclass(frozen=True)
class Panel:
    """One realised history. Arrays are geo by week; spend and outcomes are per 100k."""

    population: Array
    spend: Mapping[str, Array]
    email: Array
    searches: Array
    expected: Array
    conversions: Array


def adstock(spend: Array, carryover: float) -> Array:
    """Geometric carryover with weights summing to one, along the last axis."""
    out = np.empty_like(spend)
    state = np.zeros(spend.shape[:-1])
    for week in range(spend.shape[-1]):
        state = carryover * state + (1.0 - carryover) * spend[..., week]
        out[..., week] = state
    return out


def hill(x: Array, half: float, slope: float) -> Array:
    powered = np.power(np.maximum(x, 0.0), slope)
    return np.asarray(powered / (powered + half**slope), dtype=np.float64)


def _ar1(rng: np.random.Generator, shape: tuple[int, int], sd: float, memory: float) -> Array:
    shocks = rng.normal(0.0, sd * np.sqrt(1.0 - memory**2), shape)
    out = np.empty(shape)
    out[:, 0] = rng.normal(0.0, sd, shape[0])
    for week in range(1, shape[1]):
        out[:, week] = memory * out[:, week - 1] + shocks[:, week]
    return out


def draw(world: World) -> Draws:
    rng = np.random.default_rng(world.seed)
    shape = (world.geos, world.weeks)
    t = np.arange(world.weeks)

    population = np.clip(rng.lognormal(np.log(12.0), 0.6, world.geos), 3.0, 60.0)
    level = world.baseline * rng.lognormal(0.0, world.baseline_spread, world.geos)
    season = (
        1.0 + 0.10 * np.sin(2 * np.pi * (t - 20) / 52.18) + 0.04 * np.cos(4 * np.pi * t / 52.18)
    )
    trend = 1.0 + 0.08 * t / 104.0
    national = _ar1(rng, (1, world.weeks), 0.02, 0.6)
    local = _ar1(rng, shape, world.demand_noise, world.demand_memory)
    organic = level[:, None] * season * trend * np.exp(local + national)

    # Brand runs in national flights with local weight; social is always on and pulsed.
    # Both lean towards the busy season, as real plans do.
    flight = np.repeat(rng.choice([0.25, 1.0, 1.75], size=world.weeks // 4 + 1), 4)[: world.weeks]
    pulse = np.repeat(rng.lognormal(0.0, 0.3, world.weeks // 2 + 1), 2)[: world.weeks]
    lean = season
    planned = {
        "brand": world.brand_spend * flight * lean * rng.lognormal(0.0, 0.30, shape),
        "social": world.social_spend * pulse * lean * rng.lognormal(0.0, 0.30, shape),
    }

    return Draws(
        population=population,
        organic=organic,
        planned_spend=planned,
        email=rng.poisson(1.5, world.weeks)[None, :] * rng.uniform(0.8, 1.2, (world.geos, 1)),
        click_share=np.clip(world.click_share * np.exp(_ar1(rng, shape, 0.12, 0.7)), 0.05, 0.95),
        cost_per_click=world.cost_per_click * np.exp(_ar1(rng, (1, world.weeks), 0.08, 0.8)),
        effect_scale={c: rng.lognormal(0.0, world.effect_spread, world.geos) for c in CHANNELS},
        outcome_noise=rng.standard_normal(shape),
    )


def run(
    world: World,
    draws: Draws | None = None,
    *,
    planned_spend: Mapping[str, Array] | None = None,
    search_scale: Array | float = 1.0,
    search_spend: Array | None = None,
) -> Panel:
    """Play the world forward.

    By default paid search keeps buying its usual share of whatever is searched.
    ``search_scale`` multiplies that share (0 switches search off). ``search_spend``
    instead pins the spend, which is how a fixed budget behaves.
    """
    draws = draws or draw(world)
    spend = dict(planned_spend or draws.planned_spend)

    media = np.zeros_like(draws.organic)
    for name, response in (("brand", world.brand), ("social", world.social)):
        lift = response.top * hill(
            adstock(spend[name], response.carryover), response.half, response.slope
        )
        media += draws.effect_scale[name][:, None] * lift
    owned = world.email_effect * draws.email

    demand = draws.organic + media + owned
    searched = demand if world.media_creates_searches else draws.organic + owned + media.mean()
    searches = world.searches_per_conversion * searched

    if search_spend is None:
        share = np.clip(draws.click_share * search_scale, 0.0, 0.95)
    else:
        share = np.clip(search_spend / (draws.cost_per_click * searches), 0.0, 0.95)
    spend["search"] = share * searches * draws.cost_per_click
    from_search = (
        draws.effect_scale["search"][:, None]
        * searches
        * world.search_top
        * (1.0 - np.exp(-world.search_rate * share))
        / world.search_rate
    )

    expected = demand + from_search
    people = draws.population[:, None]
    conversions = np.maximum(expected + draws.outcome_noise * np.sqrt(expected / people), 0.0)
    return Panel(draws.population, spend, draws.email, searches, expected, conversions)


def value(world: World, panel: Panel, weeks: slice = slice(None)) -> float:
    """Expected conversion value, in dollars per week-100k summed over geos and weeks."""
    weighted = panel.expected[:, weeks] * panel.population[:, None]
    return float(world.value_per_conversion * weighted.sum())


def outlay(panel: Panel, channel: str, weeks: slice = slice(None)) -> float:
    return float((panel.spend[channel][:, weeks] * panel.population[:, None]).sum())


def true_roi(
    world: World, weeks: slice | None = None, *, pin_search: bool = True
) -> dict[str, float]:
    """Return on each channel's spend: value lost if it had never run, per dollar.

    With ``pin_search`` the other channels' spend is held where it was, which is the
    effect a media mix model estimates. Without it, search spend is left to follow the
    searches that disappear, which is what a holdout in the field measures.
    """
    weeks = weeks or slice(0, world.train_weeks)
    draws = draw(world)
    actual = run(world, draws)
    out: dict[str, float] = {}
    for channel in CHANNELS:
        if channel == "search":
            without = run(world, draws, search_scale=0.0)
        else:
            dark = dict(draws.planned_spend)
            dark[channel] = np.zeros_like(dark[channel])
            without = run(
                world,
                draws,
                planned_spend=dark,
                search_spend=actual.spend["search"] if pin_search else None,
            )
        lost = value(world, actual, weeks) - value(world, without, weeks)
        out[channel] = lost / outlay(actual, channel, weeks)
    return out


def without_mediation(world: World) -> World:
    """The same market with the arrow from media to searches cut."""
    return replace(world, media_creates_searches=False)
