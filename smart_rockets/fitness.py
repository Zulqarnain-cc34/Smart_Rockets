"""How good (fitness) and how new (novelty) each flight was."""
import numpy as np

from .config import CRASHED, HEIGHT, HIT, MAX_DIST, MAX_FUEL, N_FRAMES, WIDTH


def fitness(result, cfg):
    """Fitness of every rocket (higher = better).

        reached the target:  2 + speed (0..1) + 0.5 * fuel saving (0..1)    -> 2 .. 3.5
        missed:              how close its CLOSEST approach was (0..1),
                             times cfg.crash_factor if it crashed

    So any hit beats any miss, and among hits the faster, thriftier one wins: the GA
    keeps improving after the first hit.
    """
    closeness = 1 - np.clip(result.closest / MAX_DIST, 0, 1)
    miss = np.where(result.status == CRASHED, closeness * cfg.crash_factor, closeness)
    speed = 1 - result.end_frame / N_FRAMES
    fuel_saving = 1 - result.fuel / MAX_FUEL
    return np.where(result.status == HIT, 2 + speed + 0.5 * fuel_saving, miss)


def routes(result):
    """Each rocket's route as one row of numbers: its route points scaled to 0..1,
    shape (n, 2 * N_ROUTE_POINTS). Two rockets that flew the same way have nearby rows."""
    return (result.route_points / [WIDTH, HEIGHT]).reshape(result.n, -1)


def novelty(routes, archive, n_neighbours):
    """How new each route is: its mean distance to the n_neighbours most similar routes
    (in this generation and in the archive of past routes). A route nobody flew before
    gets a high value."""
    others = np.vstack([routes, archive]) if len(archive) else routes
    dist = np.sqrt(((routes[:, None, :] - others[None, :, :]) ** 2).sum(-1))
    dist[np.arange(len(routes)), np.arange(len(routes))] = np.inf     # don't compare a route with itself
    n_neighbours = max(1, min(n_neighbours, len(others) - 1))
    return np.sort(dist, 1)[:, :n_neighbours].mean(1)
