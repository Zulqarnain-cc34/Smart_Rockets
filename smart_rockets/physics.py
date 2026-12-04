"""Physics: fly a whole population (or many populations) for one generation.

Two engines compute exactly the same flights:
    "numba"  compiled machine code, rockets spread over the CPU cores; each rocket stops
             computing the moment it hits or crashes (fast; used when numba is installed)
    "numpy"  all rockets as arrays, frame by frame (the reference: short and easy to read)
tests/test_engines.py checks that both give the same results.

Every frame, for every rocket that is still flying:
    1. hit?    centre within TARGET_RADIUS of the target   -> status HIT, stop
       crash?  its box touches a wall or an obstacle        -> status CRASHED, stop
    2. read the thrust_command of this frame (4 thrusts) and move:
           spin:     omega' = omega * (1 - angular_drag) + INV_MASS * TORQUE_SCALE * sum(x_k * thrust_k)
                     theta' = theta + (omega + omega') / 2
           push:     a      = INV_MASS * sum(thrust_k) along the nose (-sin theta', cos theta'), minus gravity
                     v'     = v * (1 - drag) + a
                     x'     = x + (v + v') / 2
    3. note what the GA needs: closest distance, fuel, route points, obstacle side, traits.

Recording the full path costs memory and time, so it is optional (record=True for the
window and pictures). The GA only needs the outcome.
"""
import math
from dataclasses import dataclass
from typing import Optional

import numpy as np

from ._numba import HAVE_NUMBA, numba
from .config import (CRASHED, FLYING, HEIGHT, HIT, INV_MASS, N_FRAMES, N_ROUTE_POINTS, ROCKET_SIZE,
                     START, TARGET, TARGET_RADIUS, THRUSTER_X, TORQUE_SCALE, WIDTH)

THRUSTER_X_ARRAY = np.array(THRUSTER_X)
HALF_SIZE = ROCKET_SIZE / 2

# How each flight behaved, recorded for every rocket (cheap: no path needed).
TRAITS = ("net_turns",     # (final angle - start angle) / 360 deg; + = turned left overall
          "abs_turns",     # total rotation in either direction / 360 deg (wobbling counts)
          "peak_y",        # highest point reached (px)
          "hover_frames",  # frames flown slower than HOVER_SPEED
          "max_speed",     # fastest speed (px/frame)
          "x_span")        # max x - min x (px): how far it roamed sideways
N_TRAITS = len(TRAITS)
HOVER_SPEED = 0.5

# The frames whose position makes up a rocket's route (evenly spread over the flight).
ROUTE_FRAMES = np.linspace(N_FRAMES / N_ROUTE_POINTS, N_FRAMES - 1, N_ROUTE_POINTS).astype(np.int64)


@dataclass
class FlightResult:
    """Outcome of n rockets flying one generation."""
    status: np.ndarray                # (n,) FLYING / HIT / CRASHED at the end
    end_frame: np.ndarray             # (n,) frame it hit or crashed (N_FRAMES - 1 if it never stopped)
    closest: np.ndarray               # (n,) closest distance to the target during the flight (px)
    fuel: np.ndarray                  # (n,) total thrust used
    route_points: np.ndarray          # (n, N_ROUTE_POINTS, 2) position at ROUTE_FRAMES
    obstacle_side: np.ndarray         # (n,) -1 / +1 = passed the first obstacle on the left / right, 0 = never above it
    start: np.ndarray                 # (n, 2) start position of each rocket
    traits: np.ndarray                # (n, N_TRAITS) how it flew, see TRAITS
    path: Optional[np.ndarray] = None    # (n, N_FRAMES, 2) position every frame, only if record=True
    angles: Optional[np.ndarray] = None  # (n, N_FRAMES)    angle every frame,    only if record=True

    @property
    def n(self):
        return len(self.status)

    def take(self, idx):
        """The rockets idx (a slice or an index array) as their own FlightResult."""
        pick = lambda a: None if a is None else a[idx]
        return FlightResult(self.status[idx], self.end_frame[idx], self.closest[idx], self.fuel[idx],
                            self.route_points[idx], self.obstacle_side[idx], self.start[idx],
                            self.traits[idx], pick(self.path), pick(self.angles))


def fly(thrust_schedules, cfg, start=START, record=False, engine=None):
    """Fly every rocket's thrust_schedule (array (n, N_FRAMES, 4)) for one generation.

    start:  one (x, y) for all rockets, or an (n, 2) array with one start per rocket
    record: also keep the position and angle of every frame (for drawing)
    engine: "numba", "numpy" or None (= numba if it is installed)
    """
    engine = engine or ("numba" if HAVE_NUMBA else "numpy")
    if engine == "numba" and not HAVE_NUMBA:
        raise RuntimeError("numba is not available; use engine='numpy'")
    run = _fly_numba if engine == "numba" else _fly_numpy
    return run(thrust_schedules, cfg, _start_positions(start, len(thrust_schedules)), record)


def target_at(cfg, frame):
    """Target position at a frame (it swings left-right when cfg.moving_target > 0)."""
    return TARGET[0] + cfg.moving_target * math.sin(2 * math.pi * frame / N_FRAMES), TARGET[1]


# ---------------------------------------------------------------- helpers for both engines
def _start_positions(start, n):
    s = np.asarray(start, float)
    return np.tile(s, (n, 1)) if s.ndim == 1 else s.copy()


@dataclass
class _ObstacleInfo:
    """The obstacles as an array, plus the first obstacle's top and middle (to tell
    whether a rocket went around it on the left or the right)."""
    boxes: np.ndarray       # (n_obstacles, 4): x, y, w, h
    top: float = 0.0
    mid_x: float = 0.0
    exists: bool = False


def _obstacle_info(cfg):
    boxes = np.array(cfg.obstacles, float).reshape(-1, 4)
    if len(boxes) == 0:
        return _ObstacleInfo(boxes)
    x, y, w, h = boxes[0]
    return _ObstacleInfo(boxes, top=y + h, mid_x=x + w / 2, exists=True)


# =============================================================================
# numpy engine (reference)
# =============================================================================
def physics_step(pos, vel, theta, omega, thrust, flying, cfg):
    """Move every rocket that is still flying by one frame (rockets that stopped stay put).

    Rotation first, then translation using the NEW angle. Angle and position move by the
    average of the old and new speed (trapezoid rule)."""
    ang_acc = INV_MASS * TORQUE_SCALE * (thrust @ THRUSTER_X_ARRAY)
    omega_new = np.where(flying, omega * (1 - cfg.angular_drag) + ang_acc, omega)
    theta_new = np.where(flying, theta + (omega + omega_new) / 2, theta)
    push = INV_MASS * thrust.sum(1)                        # along the nose: (-sin, cos)
    acc = np.stack([-push * np.sin(theta_new), push * np.cos(theta_new) - cfg.gravity], 1)
    vel_new = np.where(flying[:, None], vel * (1 - cfg.drag) + acc, vel)
    pos_new = np.where(flying[:, None], pos + (vel + vel_new) / 2, pos)
    return pos_new, vel_new, theta_new, omega_new


def touching(pos, cfg):
    """True for rockets whose box touches a wall or an obstacle."""
    h = HALF_SIZE
    x, y = pos[:, 0], pos[:, 1]
    out = (x - h < 0) | (x + h > WIDTH) | (y - h < 0) | (y + h > HEIGHT)
    for ox, oy, ow, oh in cfg.obstacles:
        out |= (x + h > ox) & (x - h < ox + ow) & (y + h > oy) & (y - h < oy + oh)
    return out


def _fly_numpy(thrust_schedules, cfg, starts, record):
    n = len(thrust_schedules)
    obstacle = _obstacle_info(cfg)

    # state of every rocket
    pos, vel = starts.copy(), np.zeros((n, 2))
    theta, omega = np.full(n, math.radians(cfg.start_angle)), np.zeros(n)
    status = np.full(n, FLYING, np.int8)

    # what the GA needs afterwards
    end_frame = np.full(n, N_FRAMES - 1)
    closest = np.full(n, np.inf)
    fuel = np.zeros(n)
    route_points = np.empty((n, N_ROUTE_POINTS, 2))
    obstacle_side = np.zeros(n, np.int8)
    theta0 = theta.copy()
    abs_turn, hover, max_speed = np.zeros(n), np.zeros(n), np.zeros(n)
    peak_y, x_min, x_max = pos[:, 1].copy(), pos[:, 0].copy(), pos[:, 0].copy()
    path = np.empty((n, N_FRAMES, 2)) if record else None
    angles = np.empty((n, N_FRAMES)) if record else None
    next_point = 0

    for t in range(N_FRAMES):
        flying = status == FLYING
        if not flying.any():                            # everyone stopped: nothing changes any more
            route_points[:, next_point:] = pos[:, None]
            if record:
                path[:, t:], angles[:, t:] = pos[:, None], theta[:, None]
            break

        # 1. hit or crash?
        tx, ty = target_at(cfg, t)
        dist = np.hypot(pos[:, 0] - tx, pos[:, 1] - ty)
        closest = np.where(flying, np.minimum(closest, dist), closest)
        hit = flying & (dist < TARGET_RADIUS)
        crash = flying & ~hit & touching(pos, cfg)
        status[hit], status[crash] = HIT, CRASHED
        end_frame[hit | crash] = t
        flying = status == FLYING

        # 2. move with this frame's thrust_command
        thrust = thrust_schedules[:, t]
        fuel += np.where(flying, thrust.sum(1), 0.0)
        old_theta = theta
        pos, vel, theta, omega = physics_step(pos, vel, theta, omega, thrust, flying, cfg)

        # 3. traits, obstacle side, route points
        abs_turn += np.abs(theta - old_theta)
        speed = np.hypot(vel[:, 0], vel[:, 1])
        hover += flying & (speed < HOVER_SPEED)
        max_speed = np.where(flying, np.maximum(max_speed, speed), max_speed)
        peak_y = np.maximum(peak_y, pos[:, 1])
        x_min, x_max = np.minimum(x_min, pos[:, 0]), np.maximum(x_max, pos[:, 0])
        if obstacle.exists:
            first_time_above = (obstacle_side == 0) & (pos[:, 1] > obstacle.top)
            obstacle_side[first_time_above] = np.where(pos[first_time_above, 0] < obstacle.mid_x, -1, 1)
        if next_point < N_ROUTE_POINTS and t == ROUTE_FRAMES[next_point]:
            route_points[:, next_point] = pos
            next_point += 1
        if record:
            path[:, t], angles[:, t] = pos, theta

    traits = np.column_stack([(theta - theta0) / (2 * math.pi), abs_turn / (2 * math.pi),
                              peak_y, hover, max_speed, x_max - x_min])
    return FlightResult(status, end_frame, closest, fuel, route_points, obstacle_side, starts, traits, path, angles)


# =============================================================================
# numba engine (compiled): the same equations, one rocket at a time, rockets in parallel
# =============================================================================
if HAVE_NUMBA:
    @numba.njit(cache=True)
    def _touches(x, y, boxes):
        """True if the rocket's box at (x, y) touches a wall or one of the obstacle boxes."""
        h = HALF_SIZE
        if x - h < 0 or x + h > WIDTH or y - h < 0 or y + h > HEIGHT:
            return True
        for k in range(boxes.shape[0]):
            ox, oy, ow, oh = boxes[k, 0], boxes[k, 1], boxes[k, 2], boxes[k, 3]
            if x + h > ox and x - h < ox + ow and y + h > oy and y - h < oy + oh:
                return True
        return False

    @numba.njit(parallel=True, cache=True)
    def _kernel(thrust_schedules, starts, theta0, gravity, drag, angular_drag, boxes, target_amplitude,
                route_frames, obstacle_top, obstacle_mid_x, has_obstacle, record,
                status, end_frame, closest, fuel, route_points, obstacle_side, traits, path, angles):
        """Fill the output arrays (status ... angles) for every rocket. Runs rockets in parallel."""
        n, n_frames = thrust_schedules.shape[0], thrust_schedules.shape[1]
        n_points = route_frames.shape[0]
        for i in numba.prange(n):
            # state of rocket i
            x, y = starts[i, 0], starts[i, 1]
            vx = vy = omega = 0.0
            theta = theta0
            state, end, near, used, side, point = FLYING, n_frames - 1, np.inf, 0.0, 0, 0
            abs_turn, peak_y, hover, max_speed, x_min, x_max = 0.0, y, 0.0, 0.0, x, x

            for t in range(n_frames):
                # 1. hit or crash?
                if state == FLYING:
                    tx = TARGET[0] + target_amplitude * math.sin(2 * math.pi * t / n_frames)
                    dist = math.hypot(x - tx, y - TARGET[1])
                    near = min(near, dist)
                    if dist < TARGET_RADIUS:
                        state, end = HIT, t
                    elif _touches(x, y, boxes):
                        state, end = CRASHED, t

                # 2. move with this frame's thrust_command
                if state == FLYING:
                    t1, t2, t3, t4 = (thrust_schedules[i, t, 0], thrust_schedules[i, t, 1],
                                      thrust_schedules[i, t, 2], thrust_schedules[i, t, 3])
                    total = t1 + t2 + t3 + t4
                    used += total
                    torque = (t1 * THRUSTER_X_ARRAY[0] + t2 * THRUSTER_X_ARRAY[1]
                              + t3 * THRUSTER_X_ARRAY[2] + t4 * THRUSTER_X_ARRAY[3])
                    omega_new = omega * (1 - angular_drag) + INV_MASS * TORQUE_SCALE * torque
                    abs_turn += abs((omega + omega_new) / 2)
                    theta = theta + (omega + omega_new) / 2
                    omega = omega_new
                    push = INV_MASS * total
                    vx_new = vx * (1 - drag) - push * math.sin(theta)
                    vy_new = vy * (1 - drag) + push * math.cos(theta) - gravity
                    x += (vx + vx_new) / 2
                    y += (vy + vy_new) / 2
                    vx, vy = vx_new, vy_new

                    # 3. traits and obstacle side
                    speed = math.sqrt(vx * vx + vy * vy)
                    if speed < HOVER_SPEED:
                        hover += 1.0
                    max_speed = max(max_speed, speed)
                    peak_y, x_min, x_max = max(peak_y, y), min(x_min, x), max(x_max, x)
                    if has_obstacle and side == 0 and y > obstacle_top:
                        side = -1 if x < obstacle_mid_x else 1

                if point < n_points and t == route_frames[point]:
                    route_points[i, point, 0], route_points[i, point, 1] = x, y
                    point += 1
                if record:
                    path[i, t, 0], path[i, t, 1], angles[i, t] = x, y, theta
                elif state != FLYING:              # stopped and nothing to record: fill the rest, done
                    while point < n_points:
                        route_points[i, point, 0], route_points[i, point, 1] = x, y
                        point += 1
                    break

            status[i], end_frame[i], closest[i], fuel[i], obstacle_side[i] = state, end, near, used, side
            traits[i, 0] = (theta - theta0) / (2 * math.pi)
            traits[i, 1] = abs_turn / (2 * math.pi)
            traits[i, 2], traits[i, 3], traits[i, 4], traits[i, 5] = peak_y, hover, max_speed, x_max - x_min


def _fly_numba(thrust_schedules, cfg, starts, record):
    n = len(thrust_schedules)
    obstacle = _obstacle_info(cfg)
    status = np.zeros(n, np.int8)
    end_frame = np.zeros(n, np.int64)
    closest = np.zeros(n)
    fuel = np.zeros(n)
    route_points = np.empty((n, N_ROUTE_POINTS, 2))
    obstacle_side = np.zeros(n, np.int8)
    traits = np.zeros((n, N_TRAITS))
    path = np.empty((n, N_FRAMES, 2)) if record else np.empty((1, 1, 2))   # numba needs an array either way
    angles = np.empty((n, N_FRAMES)) if record else np.empty((1, 1))
    _kernel(np.ascontiguousarray(thrust_schedules, dtype=np.float64), starts, math.radians(cfg.start_angle),
            float(cfg.gravity), float(cfg.drag), float(cfg.angular_drag), obstacle.boxes,
            float(cfg.moving_target), ROUTE_FRAMES, obstacle.top, obstacle.mid_x, obstacle.exists, record,
            status, end_frame, closest, fuel, route_points, obstacle_side, traits, path, angles)
    return FlightResult(status, end_frame, closest, fuel, route_points, obstacle_side, starts, traits,
                        path if record else None, angles if record else None)
