"""
Smart Rockets: a genetic algorithm that evolves how rockets fire their thrusters,
with 2D physics (gravity, drag, an obstacle).

Modules, each with one job (only `render` needs pygame):

    config      fixed constants of the screen and rocket, and Config (world + GA settings)
    physics     fly(): simulate a whole population for one generation, all rockets at once
    fitness     fitness(), routes and novelty
    genetics    GA operators: random thrust_schedules, tournament, make_children
    population  Population: step() = fly + judge + make the next generation
    batch       Batch: many populations sharing one physics call (experiments)
    qd          MapElites: collect many KINDS of flight instead of one best rocket
    checkpoint  save / load a Population (resume exactly where it stopped)
    render      pygame window that replays each flown generation
    cli         command line (window, headless, many populations)

Names: a rocket's FlightPlan is its thrust_schedule, an array (N_FRAMES, 4) with one
thrust_command (4 thrusts) per frame.
    thrust_schedules[i]        thrust_schedule of rocket i
    thrust_schedules[i, t]     its thrust_command at frame t
    thrust_schedules[i, t, k]  thrust of thruster k at frame t
"""
__version__ = "1.0.0"

from . import checkpoint
from .config import WORLDS, Config, make_config
from .fitness import fitness, novelty, routes
from .physics import FlightResult, fly
from .population import Population, log_line

__all__ = ["__version__", "Config", "make_config", "WORLDS", "FlightResult", "fly", "fitness", "routes",
           "novelty", "Population", "log_line", "checkpoint"]
