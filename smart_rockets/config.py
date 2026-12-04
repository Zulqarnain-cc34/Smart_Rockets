"""Fixed constants of the screen and the rocket, and the adjustable settings (Config)."""
import math
from dataclasses import asdict, dataclass, field, fields

# ---------------------------------------------------------------- screen
WIDTH, HEIGHT = 1200, 800        # px; physics uses y pointing UP (the window flips it)
START = (600.0, 100.0)           # launch position of the rocket's centre
START_ANGLE = 20.0               # degrees; 0 = nose straight up, + = turned left
TARGET = (600.0, 700.0)
TARGET_RADIUS = 25.0             # the rocket's centre this close to the target = a hit
MAX_DIST = math.hypot(WIDTH, HEIGHT)

# ---------------------------------------------------------------- rocket
N_FRAMES = 1300                  # frames in one flight = thrust_commands in one thrust_schedule
N_THRUSTERS = 4
MAX_THRUST = 0.1                 # every thrust is in [0, MAX_THRUST): thrusters only push
THRUSTER_X = (7.5, 15.0, -7.5, -15.0)   # x offset of T1..T4 from the centre (T1, T2 right; T3, T4 left)
ROCKET_SIZE = 30                 # the rocket is a 30 x 30 box around its centre
INV_MASS = 0.01                  # 1 / mass: acceleration = INV_MASS * force (rotation uses it too)
TORQUE_SCALE = 0.005             # torque = TORQUE_SCALE * sum(x_k * thrust_k)
MAX_FUEL = N_FRAMES * N_THRUSTERS * MAX_THRUST   # fuel used by full thrust on every frame

# ---------------------------------------------------------------- flight outcome
FLYING, HIT, CRASHED = 0, 1, 2
N_ROUTE_POINTS = 10              # a route = the position at 10 moments of the flight (for novelty)


# ---------------------------------------------------------------- adjustable settings
@dataclass
class Config:
    """World and GA settings. The defaults are the "standard" world."""
    world: str = "standard"
    population_size: int = 50           # rockets per generation

    # world
    gravity: float = 0.0012             # px/frame^2 down; hovering needs a total thrust of ~0.12
    drag: float = 0.0002                # share of velocity lost per frame (terminal speed ~10 px/frame)
    angular_drag: float = 0.01          # share of spin lost per frame
    obstacles: list = field(default_factory=lambda: [(450.0, 390.0, 300.0, 20.0)])  # (x, y, w, h); (x, y) = bottom-left
    moving_target: float = 0.0          # how far the target swings left-right (px); 0 = it stays still
    random_start: bool = False          # a new random start x every generation
    start_angle: float = START_ANGLE    # degrees at launch

    # GA: how children are made
    n_elites: int = 2                   # best rockets copied unchanged into the next generation
    tournament_size: int = 3            # rockets per selection tournament (the best one becomes a parent)
    mutation_rate: float = 0.01         # chance per thrust_command to be replaced by a random one
    block_mutation_chance: float = 0.5  # chance per child of one block mutation (see genetics.make_children)
    block_max_len: int = 150            # longest block (frames)
    block_offset_std: float = 0.03      # how much a block mutation shifts the thrust (standard deviation)

    # GA: how rockets are judged
    crash_factor: float = 0.5           # a crashed rocket's fitness is multiplied by this
    novelty_weight: float = 0.5         # weight of novelty when picking parents (0 = fitness only)
    novelty_neighbours: int = 10        # novelty = mean distance to the 10 nearest routes
    archive_per_generation: int = 2     # most novel routes remembered after each generation
    archive_size: int = 500             # the archive keeps only the newest routes

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d):
        """Config from a saved dict. Settings saved under an older name are renamed;
        unknown settings are ignored."""
        d = {OLD_SETTING_NAMES.get(k, k): v for k, v in d.items()}
        known = {f.name for f in fields(cls)}
        d = {k: v for k, v in d.items() if k in known}
        d["world"] = OLD_WORLD_NAMES.get(d.get("world"), d.get("world", "standard"))
        d["obstacles"] = [tuple(map(float, o)) for o in d.get("obstacles", [])]
        return cls(**d)


# Names used by older checkpoints -> current names.
OLD_SETTING_NAMES = {"pop": "population_size", "elites": "n_elites", "tournament": "tournament_size",
                     "block_mutation": "block_mutation_chance", "block_len": "block_max_len",
                     "block_sigma": "block_offset_std", "novelty_k": "novelty_neighbours",
                     "archive_add": "archive_per_generation", "archive_max": "archive_size"}
OLD_WORLD_NAMES = {"v2": "standard", "classic": "empty"}

WORLDS = {
    "standard": {},                     # gravity, drag and one obstacle (the defaults above)
    "empty": dict(gravity=0.0, drag=0.0, angular_drag=0.0, obstacles=[], novelty_weight=0.0),
}


def make_config(world="standard", **changes):
    """Config for a named world. Keyword arguments override settings; None means "keep"."""
    if world not in WORLDS:
        raise ValueError(f"unknown world {world!r}, choose from {sorted(WORLDS)}")
    settings = dict(WORLDS[world], world=world)
    settings.update({k: v for k, v in changes.items() if v is not None})
    return Config(**settings)
