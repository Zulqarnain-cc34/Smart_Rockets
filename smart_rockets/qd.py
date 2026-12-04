"""Discovery without a target: MAP-Elites (quality diversity).

Behaviour is split into a grid of KINDS of flight (the descriptors below). Every cell keeps
the best rocket of its kind. A new rocket only competes with rockets that fly the same way,
so a spinner survives because it is the best spinner, not because it got near a target.
Parents are picked evenly from all filled cells, so rare kinds keep producing children.

    from smart_rockets import make_config
    from smart_rockets.qd import MapElites
    grid = MapElites(make_config(), seed=0)
    grid.run(1_000_000)             # flights
    grid.coverage                   # share of the grid's kinds found

Quality inside a cell (there is no target): stay in the air longer, then use less fuel.
"""
import json
from dataclasses import dataclass

import numpy as np

from . import genetics
from .config import CRASHED, MAX_FUEL, N_FRAMES, N_THRUSTERS, Config
from .physics import TRAITS, fly


@dataclass(frozen=True)
class Descriptor:
    """One axis of the grid: a behaviour value cut into bins."""
    name: str
    edges: tuple            # bin edges; values outside go into the first / last bin
    label: str

    @property
    def bins(self):
        return len(self.edges) - 1


DESCRIPTORS = (
    Descriptor("net_turns", (-9, -3, -2, -1, -0.5, -0.15, 0.15, 0.5, 1, 2, 3, 9), "net turns (+ = left)"),
    Descriptor("peak_y", (0, 100, 200, 300, 400, 500, 600, 700, 9999), "highest point (px)"),
    Descriptor("hover_share", (0, 0.05, 0.15, 0.3, 0.5, 1.01), "share of time hovering"),
    Descriptor("final_x", (-9999, 200, 400, 600, 800, 1000, 9999), "where it ends (x, px)"),
)


def descriptor_values(result, names):
    """(n, len(names)) behaviour values of every flight in a FlightResult."""
    trait = dict(zip(TRAITS, result.traits.T))
    frames_flown = result.end_frame + 1
    derived = dict(hover_share=trait["hover_frames"] / frames_flown,
                   final_x=result.route_points[:, -1, 0],
                   survival=frames_flown / N_FRAMES)
    return np.column_stack([trait[name] if name in trait else derived[name] for name in names])


def quality(result):
    """Higher = better within a cell: survive longer (crash late or never), then save fuel."""
    survival = np.where(result.status == CRASHED, (result.end_frame + 1) / N_FRAMES, 1.0)
    return survival + 0.2 * (1 - result.fuel / MAX_FUEL)


# Arrays with one entry per cell; saved and loaded by name.
CELL_ARRAYS = ("thrust_schedules", "quality", "values", "traits", "status", "found_at")


class MapElites:
    def __init__(self, cfg: Config, seed=None, descriptors=DESCRIPTORS, batch=1000, init=5000, smooth=True):
        """batch:  rockets flown per step
        init:   the first `init` flights are random (smooth ones if smooth=True); after that,
                children of the elites"""
        self.cfg, self.descriptors, self.batch, self.init, self.smooth = cfg, descriptors, batch, init, smooth
        self.rng = np.random.default_rng(seed)
        self.shape = tuple(d.bins for d in descriptors)
        n_cells = int(np.prod(self.shape))
        self.thrust_schedules = np.zeros((n_cells, N_FRAMES, N_THRUSTERS), np.float32)   # the elite of every cell
        self.quality = np.full(n_cells, -np.inf)          # -inf = empty cell
        self.values = np.zeros((n_cells, len(descriptors)))
        self.traits = np.zeros((n_cells, len(TRAITS)))
        self.status = np.zeros(n_cells, np.int8)
        self.found_at = np.full(n_cells, -1)              # flight count when the cell was first filled
        self.flights = 0
        self.history = []                                 # (flights, filled cells, sum of quality)

    # ---------------------------------------------------------------- the grid
    @property
    def filled(self):
        return np.isfinite(self.quality)

    @property
    def coverage(self):
        return self.filled.mean()

    def cells(self, values):
        """Cell index of every row of behaviour values."""
        idx = [np.clip(np.searchsorted(d.edges, values[:, j], side="right") - 1, 0, d.bins - 1)
               for j, d in enumerate(self.descriptors)]
        return np.ravel_multi_index(idx, self.shape)

    # ---------------------------------------------------------------- one step
    def new_thrust_schedules(self, n):
        """Random thrust_schedules at first, then children of two random elites."""
        if self.flights < self.init or not self.filled.any():
            make = genetics.smooth_thrust_schedules if self.smooth else genetics.random_thrust_schedules
            return make(self.rng, n)
        elites = np.flatnonzero(self.filled)
        parent_a, parent_b = self.rng.choice(elites, n), self.rng.choice(elites, n)
        return genetics.make_children(self.rng, self.thrust_schedules, parent_a, parent_b, self.cfg)

    def insert(self, thrust_schedules, result):
        """Put every flight in its cell if it beats that cell's elite. Returns how many cells improved."""
        values = descriptor_values(result, [d.name for d in self.descriptors])
        cell, q = self.cells(values), quality(result)

        # the best new flight of every cell (sort by cell, best first; keep the first of each cell)
        order = np.lexsort((-q, cell))
        first_of_cell = np.r_[True, cell[order][1:] != cell[order][:-1]]
        best = order[first_of_cell]
        best = best[q[best] > self.quality[cell[best]]]       # only if it beats the current elite

        c = cell[best]
        self.found_at[c[~self.filled[c]]] = self.flights
        self.thrust_schedules[c], self.quality[c], self.values[c] = thrust_schedules[best], q[best], values[best]
        self.traits[c], self.status[c] = result.traits[best], result.status[best]
        return len(c)

    def step(self):
        n = self.batch
        # Stored elites are float32, so fly float32 values too: a re-flown elite then gives
        # exactly the same flight.
        thrust_schedules = self.new_thrust_schedules(n).astype(np.float32).astype(np.float64)
        result = fly(thrust_schedules, self.cfg)
        self.flights += n
        improved = self.insert(thrust_schedules, result)
        self.history.append((self.flights, int(self.filled.sum()), float(self.quality[self.filled].sum())))
        return improved

    def run(self, flights, progress=False):
        while self.flights < flights:
            self.step()
            if progress and (self.flights // self.batch) % 50 == 0:
                print(f"\r{self.flights:,} flights  {self.filled.sum():,}/{self.quality.size:,} kinds found "
                      f"({self.coverage:.1%})", end="", flush=True)
        if progress:
            print()
        return self

    # ---------------------------------------------------------------- save / load
    def save(self, path):
        np.savez_compressed(path, **{name: getattr(self, name) for name in CELL_ARRAYS},
                            history=np.array(self.history), flights=self.flights,
                            cfg=json.dumps(self.cfg.to_dict()),
                            descriptors=json.dumps([d.__dict__ for d in self.descriptors]),
                            rng=json.dumps(self.rng.bit_generator.state))

    @classmethod
    def load(cls, path):
        z = np.load(path, allow_pickle=False)
        descriptors = tuple(Descriptor(d["name"], tuple(d["edges"]), d["label"])
                            for d in json.loads(str(z["descriptors"])))
        grid = cls(Config.from_dict(json.loads(str(z["cfg"]))), descriptors=descriptors)
        for name in CELL_ARRAYS:
            saved_as = "genes" if name == "thrust_schedules" and name not in z.files else name   # older saves
            setattr(grid, name, z[saved_as])
        grid.history = [tuple(h) for h in z["history"].tolist()]
        grid.flights = int(z["flights"])
        grid.rng.bit_generator.state = json.loads(str(z["rng"]))
        return grid
