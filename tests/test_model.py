import numpy as np
import pytest

from priorlift import budget, forecast, model
from priorlift.simulate import CHANNELS, World, run
from priorlift.store import read, write

WORLD = World(seed=6, geos=8, train_weeks=60)


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    path = tmp_path_factory.mktemp("db") / "m.duckdb"
    write(path, WORLD, run(WORLD), {})
    return read(path)


@pytest.fixture(scope="module")
def trace(data):
    return model.fit(data, 80.0, capture=True, draws=100, tune=200, chains=2, seed=1)


def test_coefficient_reproduces_the_roi_it_came_from(data, trace):
    """Contribution computed from the response curve, per dollar, must equal the ROI."""
    post = trace["posterior"].isel(chain=0, draw=-1)
    scales = model.Scales.of(data, 80.0)
    weight = data.population[:, None] * data.training
    for c, channel in enumerate(CHANNELS):
        kernel = float(post["carryover"][c]) ** np.arange(model.CARRYOVER_WEEKS)
        kernel /= kernel.sum()
        x = data.spend[channel] / scales.spend[c]
        carried = np.stack([np.convolve(row, kernel)[: data.weeks] for row in x])
        if channel == "search":  # no carryover when the capture term is on
            carried = x
        decay = np.exp(-float(post["steepness"][c]) * carried)
        shape = (1 - decay) / (1 + decay) * post["geo_scale"].to_numpy()[:, c, None]
        worth = 80.0 * float(post["coefficient"][c]) * (shape * weight).sum()
        assert worth / (data.spend[channel] * weight).sum() == pytest.approx(
            float(post["roi"][c]), rel=1e-6
        )


def test_deviation_is_centred_and_blind_to_dark_weeks(data):
    deviation = model.search_deviation(data)
    np.testing.assert_allclose((deviation * data.training).sum(axis=1), 0.0, atol=1e-6)


def test_holdout_outcomes_never_reach_the_model(data):
    hidden = data.conversions.copy()
    hidden[data.holdout] = 1e9
    tampered = type(data)(**{**vars(data), "conversions": hidden})
    point = model.build(data, 80.0, model.UNCALIBRATED, True).initial_point()
    logps = [
        model.build(d, 80.0, model.UNCALIBRATED, True).compile_logp()(point)
        for d in (data, tampered)
    ]
    assert logps[0] == pytest.approx(logps[1])


def test_forecast_is_finite_and_scored(data, trace):
    # last_year needs a year of history before the holdout, which this panel has.
    result = forecast.score(trace, data)
    assert 0 < result["national_week_mape"] < 0.2
    assert 0.5 < result["coverage_90"] <= 1.0


def test_plan_keeps_the_total_and_the_limits(data, trace):
    scales = model.Scales.of(data, 80.0)
    plan = budget.allocate(trace, data, scales)
    assert plan.spend.sum() == pytest.approx(scales.spend.sum())
    ratio = plan.spend / scales.spend
    assert ratio.min() >= 0.5 - 1e-6 and ratio.max() <= 1.5 + 1e-6
    assert plan.predicted_gain >= 0


def test_best_split_in_the_market_beats_the_current_one():
    market, current = budget.Market(WORLD), np.array([700.0, 600.0, 500.0])
    assert market.weekly_value(market.best(current)) >= market.weekly_value(current)
