"""One population of rockets: step() flies a generation, judges it and makes the next one."""
import json

import numpy as np

from . import genetics
from .config import CRASHED, HIT, N_ROUTE_POINTS, START, WIDTH, Config
from .fitness import fitness, novelty, routes
from .physics import fly


def log_line(stats):
    """One generation's stats (a dict from Population.learn) as one line of the log."""
    fastest = "-" if stats["fastest_hit_frame"] is None else stats["fastest_hit_frame"]
    return (f"gen {stats['generation']:4d}  hits {stats['hits']:3d}  crashed {stats['crashed']:3d}  "
            f"best {stats['best_fitness']:.3f}  mean {stats['mean_fitness']:.3f}  fastest hit {fastest:>4}  "
            f"closest {stats['closest']:6.1f}px  left/right {stats['hits_left']}/{stats['hits_right']}  "
            f"novelty {stats['novelty']:.3f}")


# Stat names used by older checkpoints -> current names.
OLD_STAT_NAMES = {"gen": "generation", "best_hit_frame": "fastest_hit_frame",
                  "mean_fuel_hits": "mean_fuel_of_hits"}


class Population:
    """The rockets' thrust_schedules plus everything the GA remembers between generations
    (random generator, archive of past routes, history)."""

    def __init__(self, cfg: Config, seed=None):
        self.cfg = cfg
        self.rng = np.random.default_rng(seed)          # the ONLY source of randomness
        self.thrust_schedules = genetics.random_thrust_schedules(self.rng, cfg.population_size)
        self.generation = 0
        self.archive = np.empty((0, 2 * N_ROUTE_POINTS))   # routes remembered for novelty
        self.history = []                               # one stats dict per generation (see _stats)

    # ---------------------------------------------------------------- running
    def step(self, record=False, engine=None):
        """Fly the current generation, then learn from it (see learn).
        record=True keeps every frame's position (for the window and pictures).
        Returns (FlightResult with .fitness and .novelty added, stats dict)."""
        result = fly(self.thrust_schedules, self.cfg, self.next_start(), record=record, engine=engine)
        return result, self.learn(result)

    def run(self, generations, on_generation=None):
        """Run several generations; calls on_generation(result, stats) after each one."""
        for _ in range(generations):
            result, stats = self.step()
            if on_generation:
                on_generation(result, stats)
        return self.history

    def next_start(self):
        """Start position of the coming generation (uses the rng only if random_start)."""
        if self.cfg.random_start:
            return (float(self.rng.uniform(150, WIDTH - 150)), START[1])
        return START

    def learn(self, result):
        """Everything after the flight: judge it, remember new routes, make the next generation.

        Kept apart from step() so a Batch can fly many populations in ONE physics call and
        then let each population learn from its own part of the result."""
        fit = fitness(result, self.cfg)
        route = routes(result)
        nov = novelty(route, self.archive, self.cfg.novelty_neighbours)
        stats = self._stats(result, fit, nov)
        self.history.append(stats)
        self._remember_novel_routes(route, nov)
        self.thrust_schedules = self._next_generation(fit, nov)
        self.generation += 1
        result.fitness, result.novelty = fit, nov
        return stats

    # ---------------------------------------------------------------- internals
    def _remember_novel_routes(self, route, nov):
        """Archive the most novel routes, so "new" also means new compared with the past."""
        most_novel = route[np.argsort(-nov)[: self.cfg.archive_per_generation]]
        self.archive = np.vstack([self.archive, most_novel])[-self.cfg.archive_size:]

    def _next_generation(self, fit, nov):
        """Elites = the best by fitness. Parents are picked by
        selection score = rank in fitness + novelty_weight * rank in novelty."""
        selection_score = genetics.ranks(fit) + self.cfg.novelty_weight * genetics.ranks(nov)
        elite_idx = np.argsort(-fit, kind="stable")[: self.cfg.n_elites]
        return genetics.next_generation(self.rng, self.thrust_schedules, selection_score, elite_idx, self.cfg)

    def _stats(self, result, fit, nov):
        """What happened in this generation, as plain numbers (None = nobody hit)."""
        hit = result.status == HIT
        any_hit = bool(hit.any())
        side = result.obstacle_side
        return dict(
            generation=self.generation,
            hits=int(hit.sum()),
            crashed=int((result.status == CRASHED).sum()),
            best_fitness=float(fit.max()),
            mean_fitness=float(fit.mean()),
            fastest_hit_frame=int(result.end_frame[hit].min()) if any_hit else None,
            mean_fuel_of_hits=float(result.fuel[hit].mean()) if any_hit else None,
            closest=float(result.closest.min()),          # closest any rocket got to the target (px)
            novelty=float(nov.mean()),                     # mean novelty of the generation's routes
            hits_left=int((hit & (side < 0)).sum()),       # hits that went around the obstacle on the left
            hits_right=int((hit & (side > 0)).sum()))      # ... and on the right

    # ---------------------------------------------------------------- save / load (see checkpoint.py)
    def state(self):
        """Everything needed to continue exactly where this population stopped."""
        return dict(thrust_schedules=self.thrust_schedules, archive=self.archive, generation=self.generation,
                    cfg=json.dumps(self.cfg.to_dict()),
                    history=json.dumps(self.history),
                    rng=json.dumps(self.rng.bit_generator.state))

    @classmethod
    def from_state(cls, s):
        population = cls(Config.from_dict(json.loads(str(s["cfg"]))))
        schedules_key = "thrust_schedules" if "thrust_schedules" in s else "genes"   # "genes" = older checkpoints
        population.thrust_schedules = np.array(s[schedules_key])
        population.archive = np.array(s["archive"])
        population.generation = int(s["generation"])
        population.history = [{OLD_STAT_NAMES.get(k, k): v for k, v in h.items()}
                              for h in json.loads(str(s["history"]))]
        population.rng.bit_generator.state = json.loads(str(s["rng"]))
        return population
