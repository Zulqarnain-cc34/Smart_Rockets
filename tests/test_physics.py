"""Physics: stopped rockets stay put; gravity pulls; no thrust and no gravity means no motion."""
import os

import numpy as np

from smart_rockets.config import CRASHED, N_FRAMES, make_config
from smart_rockets.physics import fly

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")


def test_stopped_rockets_stay_put():
    cfg = make_config()
    sched = np.zeros((1, N_FRAMES, 4))
    sched[0, :, :] = 0.1                               # full power: flies up into the obstacle
    res = fly(sched, cfg, record=True)
    assert res.status[0] == CRASHED
    e = res.end_frame[0]
    assert np.allclose(res.path[0, e:], res.path[0, e])


def test_gravity_pulls_an_idle_rocket_down():
    res = fly(np.zeros((1, N_FRAMES, 4)), make_config(), record=True)
    assert res.status[0] == CRASHED and res.path[0, res.end_frame[0], 1] < 100


def test_no_thrust_no_gravity_means_no_motion():
    res = fly(np.zeros((1, N_FRAMES, 4)), make_config("empty"), record=True)
    assert np.allclose(res.path[0], res.path[0, 0]) and res.fuel[0] == 0
