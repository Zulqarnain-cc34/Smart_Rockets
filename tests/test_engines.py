"""The numba engine computes the same flights as the numpy reference engine."""
import numpy as np
import pytest

from smart_rockets import make_config
from smart_rockets.genetics import random_thrust_schedules
from smart_rockets.physics import HAVE_NUMBA, fly

pytestmark = pytest.mark.skipif(not HAVE_NUMBA, reason="numba not installed")


@pytest.mark.parametrize("world,changes", [("empty", {}), ("standard", {}),
                                            ("standard", dict(moving_target=150.0)), ("standard", dict(start_angle=-45.0)),
                                            ("standard", dict(gravity=0.0005, obstacles=[(300.0, 300.0, 200.0, 30.0),
                                                                                   (650.0, 450.0, 250.0, 30.0)]))])
def test_numba_equals_numpy(world, changes):
    cfg = make_config(world, **changes)
    g = random_thrust_schedules(np.random.default_rng(4), 64)
    starts = np.column_stack([np.linspace(200, 1000, 64), np.full(64, 100.0)])
    a = fly(g, cfg, starts, record=True, engine="numpy")
    b = fly(g, cfg, starts, record=True, engine="numba")
    for f in ("status", "end_frame", "obstacle_side"):
        assert np.array_equal(getattr(a, f), getattr(b, f)), f
    for f in ("closest", "fuel", "route_points", "traits", "path", "angles"):
        assert np.allclose(getattr(a, f), getattr(b, f), rtol=1e-9, atol=1e-7), f
    c = fly(g, cfg, starts, record=False, engine="numba")       # early stop gives the same outcome
    assert np.array_equal(a.status, c.status) and np.allclose(a.route_points, c.route_points) and np.allclose(a.fuel, c.fuel)
    assert np.allclose(a.traits, c.traits)
