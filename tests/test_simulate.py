import numpy as np
import pytest

from priorlift.simulate import World, adstock, draw, hill, run, true_roi, without_mediation

SMALL = World(seed=3, geos=10, train_weeks=60)


def test_same_seed_same_history():
    np.testing.assert_array_equal(run(SMALL).conversions, run(SMALL).conversions)


def test_carryover_spends_every_dollar_once():
    pulse = np.zeros((1, 200))
    pulse[0, 0] = 10.0
    assert adstock(pulse, 0.6).sum() == pytest.approx(10.0)


def test_hill_is_half_at_its_half_point():
    assert hill(np.array([5.0]), 5.0, 1.7)[0] == pytest.approx(0.5)


def test_brand_creates_search_spend():
    draws = draw(SMALL)
    dark = {**draws.planned_spend, "brand": np.zeros_like(draws.organic)}
    assert run(SMALL, draws, planned_spend=dark).spend["search"].sum() < (
        run(SMALL, draws).spend["search"].sum()
    )


def test_cutting_mediation_stops_brand_creating_search_spend():
    world = without_mediation(SMALL)
    draws = draw(world)
    # Raise brand in one geo only: its searches must not move relative to the others'.
    louder = {k: v.copy() for k, v in draws.planned_spend.items()}
    louder["brand"][0] *= 3.0
    ratio = run(world, draws, planned_spend=louder).searches / run(world, draws).searches
    spread = ratio[0] - ratio[1:].mean(axis=0)
    assert np.abs(spread).max() < 0.02


def test_pinned_search_spend_is_respected():
    draws = draw(SMALL)
    wanted = np.full_like(draws.organic, 300.0)
    np.testing.assert_allclose(run(SMALL, draws, search_spend=wanted).spend["search"], wanted)


def test_field_holdouts_see_the_searches_a_channel_created():
    pinned, field = true_roi(SMALL), true_roi(SMALL, pin_search=False)
    assert field["brand"] > pinned["brand"]
    assert field["search"] == pytest.approx(pinned["search"])
