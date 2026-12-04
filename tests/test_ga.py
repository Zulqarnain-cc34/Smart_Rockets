"""GA operators, fitness, novelty, elitism."""
import numpy as np

from smart_rockets import Population, make_config
from smart_rockets import genetics
from smart_rockets.config import CRASHED, FLYING, HIT, MAX_THRUST, N_FRAMES
from smart_rockets.fitness import fitness, novelty
from smart_rockets.physics import FlightResult


def fake_result(status, end_frame, closest, fuel):
    n = len(status)
    return FlightResult(np.array(status), np.array(end_frame), np.array(closest, float), np.array(fuel, float),
                        np.zeros((n, 10, 2)), np.zeros(n, int), np.zeros((n, 2)), np.zeros((n, 6)))


def test_fitness_order_hit_faster_thriftier_closer_no_crash():
    r = fake_result([HIT, HIT, HIT, FLYING, FLYING, CRASHED],
                    [500, 900, 900, 1299, 1299, 1299], [0, 0, 0, 100, 300, 100], [100, 100, 300, 0, 0, 0])
    f = fitness(r, make_config())
    assert f[0] > f[1] > f[2] > f[3] > f[4] and f[3] > f[5]        # faster > slower > more fuel > any miss
    assert f[2] >= 2 > 1 >= f[3]


def _next_generation(thrust_schedules, elite_idx=(), **changes):
    """Children of two parents, where parent 1 always wins the tournament."""
    settings = dict(population_size=40, mutation_rate=0.0, block_mutation_chance=0.0, block_offset_std=0.5)
    settings.update(changes)
    return genetics.next_generation(np.random.default_rng(0), thrust_schedules, np.array([0.0, 1.0]),
                                    np.array(elite_idx, int), make_config(**settings))


def test_crossover_takes_one_stretch_from_partner():
    thrust_schedules = np.stack([np.zeros((N_FRAMES, 4)), np.full((N_FRAMES, 4), 0.05)])
    for child in _next_generation(thrust_schedules)[:, :, 0]:
        assert len(np.flatnonzero(np.diff(child))) <= 2              # at most one stretch from the other parent


def test_elites_copied_and_point_mutation_rate():
    thrust_schedules = np.zeros((2, N_FRAMES, 4))
    children = _next_generation(thrust_schedules, elite_idx=[1], mutation_rate=0.01)
    assert np.array_equal(children[0], thrust_schedules[1]) and not np.shares_memory(children, thrust_schedules)
    share = (children[1:] != 0).any(2).mean()
    assert 0.007 < share < 0.013                                      # ~1% of thrust_commands replaced


def test_block_mutation_is_one_contiguous_stretch_in_range():
    thrust_schedules = np.full((2, N_FRAMES, 4), 0.05)
    children = _next_generation(thrust_schedules, block_mutation_chance=1.0)
    for child in children:
        changed = np.flatnonzero((child != 0.05).any(1))
        assert 1 <= len(changed) <= 150 and np.all(np.diff(changed) == 1)
    assert children.min() >= 0 and children.max() <= MAX_THRUST


def test_numba_and_numpy_child_building_agree():
    rng = np.random.default_rng(5)
    parents = genetics.random_thrust_schedules(rng, 10)
    n = 30
    parent_a, parent_b = rng.integers(0, 10, n), rng.integers(0, 10, n)
    cuts = np.sort(rng.integers(0, N_FRAMES + 1, (n, 2)), 1)
    block_start = rng.integers(0, 1000, n)
    block_end = block_start + rng.integers(0, 150, n)
    offset = rng.normal(0, 0.05, (n, 4))
    args = (parents, parent_a, parent_b, cuts[:, 0].copy(), cuts[:, 1].copy(), block_start, block_end, offset)
    x, y = np.empty((n, N_FRAMES, 4)), np.empty((n, N_FRAMES, 4))
    genetics._build_children(*args, x)
    genetics._build_children_numpy(*args, y)
    assert np.allclose(x, y)


def test_tournament_prefers_higher_scores():
    winners = genetics.tournament(np.random.default_rng(2), np.arange(10.0), 3, 2000)
    assert winners.mean() > 6


def test_novelty_identical_routes_zero_outlier_highest():
    routes = np.zeros((6, 20))
    routes[5] += 1.0
    nov = novelty(routes, np.empty((0, 20)), 3)
    assert np.allclose(nov[:5], 0) and nov[5] == nov.max()


def test_elitism_best_never_gets_worse():
    population = Population(make_config(population_size=12), seed=0)
    best = [stats["best_fitness"] for stats in population.run(15)]
    assert all(b2 >= b1 - 1e-12 for b1, b2 in zip(best, best[1:]))
