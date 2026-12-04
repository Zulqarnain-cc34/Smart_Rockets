"""MAP-Elites keeps the best rocket per behaviour cell, and is reproducible."""
import numpy as np

from smart_rockets import make_config
from smart_rockets.physics import fly
from smart_rockets.qd import MapElites, descriptor_values, quality


def test_cell_keeps_best_and_never_gets_worse():
    grid = MapElites(make_config(), seed=0, batch=200, init=400)
    grid.run(400)
    quality_before = grid.quality.copy()
    grid.run(1200)
    was_filled = np.isfinite(quality_before)
    assert np.all(grid.quality[was_filled] >= quality_before[was_filled])
    assert grid.filled.sum() >= was_filled.sum()


def test_elite_is_really_in_its_cell():
    grid = MapElites(make_config(), seed=1, batch=200, init=200)
    grid.run(600)
    idx = np.flatnonzero(grid.filled)[:30]
    result = fly(grid.thrust_schedules[idx].astype(np.float64), grid.cfg)
    values = descriptor_values(result, [d.name for d in grid.descriptors])
    assert np.array_equal(grid.cells(values), idx)               # re-flying lands in the same cell
    assert np.array_equal(quality(result), grid.quality[idx])   # exactly the same flight


def test_same_seed_same_archive(tmp_path):
    a = MapElites(make_config(), seed=3, batch=100, init=200).run(500)
    b = MapElites(make_config(), seed=3, batch=100, init=200).run(500)
    assert np.array_equal(a.quality, b.quality)
    a.save(tmp_path / "grid.npz")
    c = MapElites.load(tmp_path / "grid.npz")
    assert np.array_equal(c.quality, a.quality) and c.flights == 500
