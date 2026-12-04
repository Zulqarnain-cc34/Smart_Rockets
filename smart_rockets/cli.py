"""Command line: window mode (default), headless, or many populations at once."""
import argparse
import json
import time
from pathlib import Path

from . import checkpoint
from .batch import Batch
from .config import N_FRAMES, WORLDS, make_config
from .population import Population, log_line


def build_parser():
    p = argparse.ArgumentParser(prog="smart-rockets", description="Smart Rockets")
    p.add_argument("--world", default="standard", choices=sorted(WORLDS),
                   help="standard (gravity, drag, obstacle) or empty (none of them)")
    p.add_argument("--seed", type=int, default=None, help="same seed = same run")
    p.add_argument("--population-size", type=int, default=None, help="rockets per generation (default 50)")
    p.add_argument("--headless", action="store_true", help="no window, one line per generation")
    p.add_argument("--gens", type=int, default=0, help="headless: generations to run (0 = forever)")
    p.add_argument("--populations", type=int, default=0, metavar="N",
                   help="headless: evolve N populations at once (seeds seed..seed+N-1), "
                        "save every population's history to --out")
    p.add_argument("--out", default="runs/batch.json", help="where --populations saves its results")
    p.add_argument("--resume", action="store_true", help="continue from the checkpoint")
    p.add_argument("--checkpoint", default=str(checkpoint.DEFAULT_PATH))
    p.add_argument("--save-every", type=int, default=10, help="save every N generations (0 = only at the end)")
    p.add_argument("--no-novelty", action="store_true", help="pick parents by fitness only")
    p.add_argument("--no-gravity", action="store_true")
    p.add_argument("--no-obstacle", action="store_true")
    p.add_argument("--moving-target", type=float, default=None, metavar="PX", help="e.g. 150")
    p.add_argument("--random-start", action="store_true")
    return p


def config_from_args(args):
    """Config for the chosen world; only the options given on the command line change it."""
    return make_config(args.world, population_size=args.population_size, moving_target=args.moving_target,
                       novelty_weight=0.0 if args.no_novelty else None,
                       gravity=0.0 if args.no_gravity else None,
                       obstacles=[] if args.no_obstacle else None,
                       random_start=True if args.random_start else None)


def make_population(args):
    """Resume from the checkpoint if asked (and it exists), otherwise start a new population."""
    if args.resume and Path(args.checkpoint).exists():
        population = checkpoint.load(args.checkpoint)
        print(f"resumed {args.checkpoint} at generation {population.generation}")
        return population
    return Population(config_from_args(args), args.seed)


def save_now(population, args):
    """True after every save_every-th generation."""
    return bool(args.save_every) and population.generation % args.save_every == 0


def run_headless(population, args):
    """Run without a window; always saves when it stops (also on Ctrl+C)."""
    t0, done = time.time(), 0
    try:
        while args.gens == 0 or done < args.gens:
            _, stats = population.step()
            done += 1
            print(log_line(stats), flush=True)
            if save_now(population, args):
                checkpoint.save(population, args.checkpoint)
    finally:
        checkpoint.save(population, args.checkpoint)
        seconds = max(time.time() - t0, 1e-9)
        rocket_frames = done * population.cfg.population_size * N_FRAMES
        print(f"{done} generations in {seconds:.1f} s ({rocket_frames / seconds / 1e3:.0f}k rocket-frames/s); "
              f"saved {args.checkpoint}")
    return population


def run_populations(args):
    """Many populations in one batch; prints one line per generation, saves all histories."""
    cfg = config_from_args(args)
    seeds = list(range(args.seed or 0, (args.seed or 0) + args.populations))
    batch = Batch([cfg] * args.populations, seeds=seeds)
    for g in range(args.gens or 100):
        hits = [stats["hits"] for stats in batch.step()]
        solved = sum(h > 0 for h in hits)
        print(f"gen {g:4d}  populations with a hit {solved:4d}/{len(hits)}  mean hits {sum(hits) / len(hits):5.1f}  "
              f"{batch.flights:,} flights  {batch.flights_per_second:,.0f} flights/s", flush=True)
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(config=cfg.to_dict(), seeds=seeds,
                                    histories=batch.histories())))
    print(f"saved {path}")


def run_window(population, args):
    from .render import Viewer                      # imported here: only the window needs pygame

    def after_each_generation(result, stats):
        print(log_line(stats), flush=True)
        if save_now(population, args):
            checkpoint.save(population, args.checkpoint)

    Viewer(population, args.checkpoint).run(on_generation=after_each_generation)


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.populations:
        run_populations(args)
    elif args.headless:
        run_headless(make_population(args), args)
    else:
        run_window(make_population(args), args)
