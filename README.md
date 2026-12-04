<div align="center">

<img src="media/rocket.png" alt="Smart Rockets logo" width="80" height="80">

# Smart Rockets

Rockets that learn to fly around an obstacle and reach a target, using a genetic algorithm and simple 2D physics.

[![tests](https://github.com/Zulqarnain-cc34/Smart_Rockets/actions/workflows/tests.yml/badge.svg)](https://github.com/Zulqarnain-cc34/Smart_Rockets/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![LinkedIn](https://img.shields.io/badge/-LinkedIn-555?logo=linkedin)](https://www.linkedin.com/in/muhammad-zulqarnain-a29664247)

<img src="media/demo.gif" alt="Demo: 80 generations of rockets learning to reach the target" width="720">

</div>

## What it does

Every rocket has four thrusters and a **flight plan**: how hard each thruster fires on every
one of the 1300 frames of a flight. No rocket can see or steer. It just plays its plan back.
Gravity pulls it down, drag slows it, and a wall sits between the launch pad and the target.

The first generation fires at random, and almost every rocket crashes. After each flight
the genetic algorithm keeps the best plans, mixes them and changes them a little, then flies
the new generation. Within a few dozen generations the rockets find a way around the wall,
and later generations get there faster and use less fuel.

<img src="media/screenshot.png" alt="Generation 250: green trails reached the target" width="720">

*Generation 250. Green trails hit the target, red ones crashed, blue ones ran out of time.*

## Getting started

Requires Python 3.9 or newer. Install it with pip straight from GitHub:

```sh
pip install "smart-rockets[fast] @ git+https://github.com/Zulqarnain-cc34/Smart_Rockets.git"
smart-rockets
```

`[fast]` adds Numba for the compiled physics; leave it out to run on plain NumPy.
`python -m smart_rockets` works too. Or work on a clone:

```sh
git clone https://github.com/Zulqarnain-cc34/Smart_Rockets.git
cd Smart_Rockets
pip install -e ".[dev]"
python main.py
```

A window opens and replays every generation as it is flown.

| Key | Action |
|---|---|
| `F` | fast mode: skip the animation, show only the final trails |
| `+` / `-` | replay faster / slower |
| `Space` | pause |
| `S` | save a checkpoint |
| `Esc`, `Q` or close the window | save and quit |

### More ways to run it

```sh
smart-rockets --resume                     # continue from checkpoints/latest.npz (in the current folder)
smart-rockets --headless --gens 200        # no window, one log line per generation
smart-rockets --world empty                # no gravity, drag or obstacle
smart-rockets --moving-target 150          # the target swings left and right
smart-rockets --random-start               # a new launch position every generation
smart-rockets --no-novelty                 # pick parents by fitness only
smart-rockets --populations 30 --gens 150  # 30 independent runs at once, saved to runs/batch.json
smart-rockets --help                       # all options
```

The same `--seed` always gives exactly the same run, and a resumed run continues exactly
as if it had never stopped.

## How it works

**Physics** (`smart_rockets/physics.py`). Two thrusters sit on each side of the rocket.
Their total push moves it along its nose, and the difference between the sides makes it turn.
Each frame the rocket checks for a hit (within 25 px of the target) or a crash (touching
a wall or the obstacle), then moves. All rockets of a generation are simulated together.
With [Numba](https://numba.pydata.org/) installed, the simulation is compiled and runs on
every CPU core. Without it, a plain NumPy version gives the same results.

**Fitness** (`smart_rockets/fitness.py`)

- reached the target: `2 + speed + 0.5 × fuel saved`, so any hit beats any miss, and faster, thriftier hits rank higher
- missed: how close its closest approach came (0 to 1), halved if it crashed

**Picking parents** (`smart_rockets/population.py`). Each rocket is ranked by fitness and by
**novelty**: how different its route was from the routes of other rockets and of past
generations. Parents win small tournaments on `rank(fitness) + 0.5 × rank(novelty)`, which
keeps the population from all copying the same almost-good route. The two best rockets are
copied unchanged into the next generation.

**Making children** (`smart_rockets/genetics.py`)

1. **crossover:** take parent A's flight plan and paste in one stretch of parent B's
2. **block mutation** (half of the children): shift the thrust over a stretch of up to 150 frames, changing a whole manoeuvre at once
3. **point mutation:** replace about 1% of the frames' thrust commands with random ones

**Many kinds of flight** (`smart_rockets/qd.py`). A MAP-Elites explorer drops the target
entirely and collects the best rocket of every *kind* of flight (spinning, climbing, hovering,
drifting left or right):

```python
from smart_rockets import make_config
from smart_rockets.qd import MapElites

grid = MapElites(make_config(), seed=0).run(200_000)   # number of flights
print(f"{grid.coverage:.0%} of the kinds of flight found")
```

## Results

<img src="media/figures/run_summary.png" alt="Hits, fitness, fastest hit and closest approach over a long run" width="720">

A long run of 1884 generations: hits per generation, fitness, the fastest hit and the
closest approach. More figures are in [`media/figures/`](media/figures), and the
presentation in [`docs/`](docs) explains the project slide by slide.

## Project layout

```
main.py              start here
smart_rockets/
    config.py        screen and rocket constants, Config (world and GA settings)
    physics.py       fly(): simulate one generation (Numba and NumPy engines)
    fitness.py       fitness, routes, novelty
    genetics.py      random flight plans, tournament, crossover and mutation
    population.py    Population: fly, judge and make the next generation
    batch.py         many populations sharing one physics call
    qd.py            MAP-Elites
    checkpoint.py    save and resume
    render.py        pygame window
    cli.py           command-line options (the smart-rockets command)
    assets/          sprite used by the window
tests/               pytest suite
tools/               make the demo video and GIF
pyproject.toml       package settings (pip install)
media/               demo video, GIF, screenshot and figures
docs/                presentation (PDF and PowerPoint) and background notes
```

## Tests

```sh
pip install -e ".[dev]"
pytest
```

The tests check, among other things, that both physics engines agree, that the same seed
gives the same run, that a resumed run matches an uninterrupted one, and that the best
rocket never gets worse from one generation to the next.

## License

MIT. See [LICENSE](LICENSE).
