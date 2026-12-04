"""Many populations at once: one physics call for all of them, then each population learns.

    from smart_rockets import make_config
    from smart_rockets.batch import Batch
    b = Batch([make_config(novelty_weight=w) for w in (0, 0.5, 1.5) for _ in range(10)], seeds=range(30))
    b.run(150)                 # 30 populations x 50 rockets x 150 generations = 225,000 flights
    b.histories()              # one list of stats dicts per population

Each population keeps its own rng, so population i gives exactly the same run as
Population(cfgs[i], seeds[i]) on its own (tests/test_batch.py checks this).
Populations may differ in GA settings and size, but world settings (gravity, drag,
obstacles, moving target) must be the same for all, because they share one physics call.
"""
import time

import numpy as np

from .config import N_FRAMES
from .physics import fly
from .population import Population

WORLD_SETTINGS = ("gravity", "drag", "angular_drag", "obstacles", "moving_target", "start_angle")


class Batch:
    def __init__(self, cfgs, seeds):
        first = cfgs[0]
        if any(getattr(c, s) != getattr(first, s) for c in cfgs for s in WORLD_SETTINGS):
            raise ValueError("all populations in a Batch need the same world settings")
        self.populations = [Population(c, s) for c, s in zip(cfgs, seeds)]
        self.cfg = first
        self.flights = 0
        self.seconds = 0.0

    def step(self, engine=None):
        """One generation for every population. Returns one stats dict per population."""
        t0 = time.perf_counter()
        sizes = [len(p.thrust_schedules) for p in self.populations]
        starts = np.concatenate([np.tile(p.next_start(), (n, 1)) for p, n in zip(self.populations, sizes)])
        result = fly(np.concatenate([p.thrust_schedules for p in self.populations]), self.cfg, starts, engine=engine)

        # population i owns rockets bounds[i] .. bounds[i + 1] - 1 of the shared result
        bounds = np.cumsum([0] + sizes)
        self.last_result, self.bounds = result, bounds      # kept for experiments that look at every flight
        stats = [p.learn(result.take(slice(a, b)))
                     for p, a, b in zip(self.populations, bounds[:-1], bounds[1:])]
        self.flights += bounds[-1]
        self.seconds += time.perf_counter() - t0
        return stats

    def run(self, generations, engine=None, progress=False):
        for g in range(generations):
            self.step(engine)
            if progress:
                print(f"\rgeneration {g + 1}/{generations}  {self.flights:,} flights  "
                      f"{self.flights_per_second:,.0f} flights/s", end="", flush=True)
        if progress:
            print()
        return self.histories()

    def histories(self):
        return [p.history for p in self.populations]

    @property
    def flights_per_second(self):
        return self.flights / max(self.seconds, 1e-9)

    @property
    def frames_per_second(self):
        return self.flights_per_second * N_FRAMES
