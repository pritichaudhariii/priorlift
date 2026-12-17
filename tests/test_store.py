import numpy as np

from priorlift.geotest import assign_cells, run_with_tests
from priorlift.simulate import CHANNELS, World, run
from priorlift.store import read, write

WORLD = World(seed=4, geos=18, train_weeks=60)


def test_round_trip_and_row_rules(tmp_path):
    cells = assign_cells(WORLD)
    panel = run_with_tests(WORLD, cells)
    write(tmp_path / "m.duckdb", WORLD, panel, cells)
    data = read(tmp_path / "m.duckdb")
    for channel in CHANNELS:
        np.testing.assert_allclose(data.spend[channel], panel.spend[channel])
    np.testing.assert_allclose(data.conversions, panel.conversions)
    assert data.test_cell == cells

    tested = sorted(g for members in cells.values() for g in members)
    donors = [g for g in range(WORLD.geos) if g not in tested]
    assert data.training[:, :60].all()
    assert not data.training[tested, 60:].any()
    assert data.training[donors][:, WORLD.test_period].all()
    assert not data.training[:, WORLD.holdout_period].any()
    assert data.holdout.sum() == WORLD.geos * WORLD.holdout_weeks


def test_works_without_tests(tmp_path):
    write(tmp_path / "m.duckdb", WORLD, run(WORLD), {})
    assert read(tmp_path / "m.duckdb").training[:, : WORLD.holdout_period.start].all()
