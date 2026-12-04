"""GA operators on thrust_schedules: make random ones, pick parents, make children.

All randomness comes from the rng passed in, so the same seed always gives the same run.

How children are made (make_children):
    1. crossover:      copy parent A's thrust_schedule and paste in one stretch of parent B's
    2. block mutation: (sometimes) shift every thruster by one random offset over a stretch
                       of frames, e.g. "thruster 2 pushes harder from frame 300 to 380"
    3. point mutation: replace about 1% of the thrust_commands with random ones

Speed: only the few random numbers are drawn here (cut points, block positions, the
positions of the point mutations); the children are then built in ONE pass over memory,
compiled with numba when available. Copying memory was the slowest part of the GA.
"""
import numpy as np

from ._numba import HAVE_NUMBA, numba
from .config import MAX_THRUST, N_FRAMES, N_THRUSTERS


# ---------------------------------------------------------------- new random thrust_schedules
def random_thrust_schedules(rng, n):
    """n random thrust_schedules, every thrust in [0, MAX_THRUST)."""
    return rng.random((n, N_FRAMES, N_THRUSTERS)) * MAX_THRUST


def smooth_thrust_schedules(rng, n, min_segments=3, max_segments=40):
    """n random thrust_schedules that hold each thruster steady for a while, then switch.

    Fully random schedules average out (50 of them make only ~7 different routes): every
    frame's push is cancelled by the next. Here each thruster gets 3-40 segments with one
    random thrust each, so a schedule really does something: spin, climb, drift, hover."""
    out = np.empty((n, N_FRAMES, N_THRUSTERS))
    frames = np.arange(N_FRAMES)
    for i in range(n):
        n_segments = int(rng.integers(min_segments, max_segments + 1))
        for thruster in range(N_THRUSTERS):
            cuts = np.sort(rng.integers(0, N_FRAMES, n_segments - 1))
            level = rng.random(n_segments) * MAX_THRUST
            out[i, :, thruster] = level[np.searchsorted(cuts, frames, side="right")]
    return out


# ---------------------------------------------------------------- picking parents
def ranks(values):
    """Rank scaled to 0..1: 0 for the lowest value, 1 for the highest (ties keep their order)."""
    r = np.argsort(np.argsort(values, kind="stable"), kind="stable")
    return r / max(1, len(values) - 1)


def tournament(rng, selection_score, tournament_size, n_winners):
    """Run n_winners tournaments: each picks tournament_size rockets at random, and the
    one with the highest selection score wins. Returns the winners' indices."""
    candidates = rng.integers(0, len(selection_score), (n_winners, tournament_size))
    best = np.argmax(selection_score[candidates], 1)
    return candidates[np.arange(n_winners), best]


# ---------------------------------------------------------------- making children
def next_generation(rng, thrust_schedules, selection_score, elite_idx, cfg):
    """The next generation: the elites copied unchanged, then children of tournament winners."""
    n_children = cfg.population_size - len(elite_idx)
    parent_a = tournament(rng, selection_score, cfg.tournament_size, n_children)
    parent_b = tournament(rng, selection_score, cfg.tournament_size, n_children)
    children = make_children(rng, thrust_schedules, parent_a, parent_b, cfg)
    return np.concatenate([thrust_schedules[elite_idx], children])


def make_children(rng, parents, parent_a, parent_b, cfg):
    """One child per pair (parents[parent_a[i]], parents[parent_b[i]]): crossover, then a
    block mutation (with chance cfg.block_mutation_chance), then point mutations.

    A single thrust_command is 1/1300 of a flight, so changing one barely changes how the
    rocket flies. The block mutation changes a whole manoeuvre at once."""
    n_children = len(parent_a)
    n_frames, n_thrusters = parents.shape[1], parents.shape[2]

    # 1. crossover: parent B's stretch is frames cross_start .. cross_end - 1
    cuts = np.sort(rng.integers(0, n_frames + 1, (n_children, 2)), 1)
    cross_start, cross_end = cuts[:, 0].copy(), cuts[:, 1].copy()

    # 2. block mutation: frames block_start .. block_end - 1 (an empty block if this child has none)
    has_block = rng.random(n_children) < cfg.block_mutation_chance
    block_len = rng.integers(1, cfg.block_max_len + 1, n_children)
    block_start = rng.integers(0, n_frames - block_len + 1)
    block_end = np.where(has_block, block_start + block_len, block_start)
    offset = rng.normal(0.0, cfg.block_offset_std, (n_children, n_thrusters))

    # 3. point mutations: draw only WHERE they go (about mutation_rate of all thrust_commands)
    n_mutations = rng.binomial(n_children * n_frames, cfg.mutation_rate)
    where = rng.integers(0, n_children * n_frames, n_mutations)
    new_commands = rng.random((n_mutations, n_thrusters)) * MAX_THRUST

    children = np.empty((n_children, n_frames, n_thrusters))
    _build_children(parents, np.asarray(parent_a), np.asarray(parent_b),
                    cross_start, cross_end, block_start, block_end, offset, children)
    children.reshape(n_children * n_frames, n_thrusters)[where] = new_commands
    return children


def _build_children_numpy(parents, parent_a, parent_b, cross_start, cross_end,
                          block_start, block_end, offset, out):
    """Crossover and block mutation into out (numpy version, the reference)."""
    for i in range(len(parent_a)):
        out[i] = parents[parent_a[i]]
        out[i, cross_start[i]:cross_end[i]] = parents[parent_b[i], cross_start[i]:cross_end[i]]
        block = out[i, block_start[i]:block_end[i]]
        np.clip(block + offset[i], 0.0, MAX_THRUST, out=block)


if HAVE_NUMBA:
    @numba.njit(cache=True)
    def _build_children(parents, parent_a, parent_b, cross_start, cross_end,
                        block_start, block_end, offset, out):
        """Same as _build_children_numpy, in one pass over memory."""
        n_children, n_frames, n_thrusters = out.shape
        for i in range(n_children):
            for t in range(n_frames):
                source = parent_b[i] if cross_start[i] <= t < cross_end[i] else parent_a[i]
                in_block = block_start[i] <= t < block_end[i]
                for k in range(n_thrusters):
                    thrust = parents[source, t, k]
                    if in_block:
                        thrust = min(max(thrust + offset[i, k], 0.0), MAX_THRUST)
                    out[i, t, k] = thrust
else:
    _build_children = _build_children_numpy
