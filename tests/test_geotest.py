import numpy as np
import pytest

from priorlift.geotest import assign_cells, priors, read_tests, run_with_tests, to_prior
from priorlift.simulate import World, true_roi
from priorlift.store import read, write


def test_cells_do_not_overlap():
    cells = assign_cells(World())
    members = [g for c in cells.values() for g in c]
    assert len(members) == len(set(members)) == 15


def test_only_the_tested_channel_goes_dark_in_its_cell():
    world = World(seed=2)
    cells = assign_cells(world)
    panel = run_with_tests(world, cells)
    for channel, members in cells.items():
        dark = panel.spend[channel][:, world.train_weeks : world.train_weeks + 10] == 0
        assert dark[members].all()
        assert dark.sum() == dark[members].sum()


def test_prior_matches_a_precise_readout():
    prior = to_prior(2.0, 0.1)
    assert prior.median == pytest.approx(2.0, rel=0.01)
    assert prior.log_sd == pytest.approx(0.05, rel=0.02)


@pytest.mark.parametrize("roi", [-0.5, 0.0, 0.3])
def test_prior_survives_a_readout_near_or_below_zero(roi):
    prior = to_prior(roi, 0.5)
    assert 0 < prior.median < 1 and np.isfinite(prior.log_sd)


def test_readouts_land_near_the_truth(tmp_path):
    world = World(seed=5)
    cells = assign_cells(world)
    write(tmp_path / "m.duckdb", world, run_with_tests(world, cells), cells)
    readouts = read_tests(read(tmp_path / "m.duckdb"), world, draws=200)
    truth = true_roi(world, pin_search=False)
    for channel, readout in readouts.items():
        assert abs(readout.roi - truth[channel]) < 3 * readout.se
    assert set(priors(readouts)) == set(truth)
