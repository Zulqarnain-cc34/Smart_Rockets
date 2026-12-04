"""Same seed = same run; a saved and resumed run continues exactly like an uninterrupted one."""
import json

import numpy as np

from smart_rockets import Config, Population, checkpoint, make_config


def test_same_seed_same_run():
    h1 = Population(make_config(population_size=10), 7).run(3)
    h2 = Population(make_config(population_size=10), 7).run(3)
    h3 = Population(make_config(population_size=10), 8).run(3)
    assert h1 == h2 and h1 != h3


def test_resume_continues_exactly(tmp_path):
    straight = Population(make_config(population_size=10), 5)
    straight.run(4)
    first = Population(make_config(population_size=10), 5)
    first.run(2)
    checkpoint.save(first, tmp_path / "ck.npz")
    resumed = checkpoint.load(tmp_path / "ck.npz")
    resumed.run(2)
    assert np.array_equal(straight.thrust_schedules, resumed.thrust_schedules)
    assert straight.history == resumed.history and resumed.generation == 4


def test_config_round_trip():
    cfg = make_config(moving_target=150.0, random_start=True)
    assert Config.from_dict(cfg.to_dict()) == cfg


def test_old_names_still_load(tmp_path):
    """Checkpoints written before the renames (genes, pop, gen, world "v2"/"classic") still load."""
    population = Population(make_config("empty", population_size=6), 1)
    population.run(2)
    state = population.state()
    old_cfg = {"pop": 6, "world": "classic", "elites": 2, "tournament": 3, "block_mutation": 0.5}
    old_history = [{"gen" if k == "generation" else "best_hit_frame" if k == "fastest_hit_frame"
                    else "mean_fuel_hits" if k == "mean_fuel_of_hits" else k: v
                    for k, v in h.items()} for h in json.loads(state["history"])]
    state = dict(state, cfg=json.dumps(old_cfg), history=json.dumps(old_history))
    state["genes"] = state.pop("thrust_schedules")
    np.savez_compressed(tmp_path / "old.npz", **state)
    loaded = checkpoint.load(tmp_path / "old.npz")
    assert loaded.cfg.world == "empty" and loaded.cfg.population_size == 6
    assert loaded.history == population.history
    assert np.array_equal(loaded.thrust_schedules, population.thrust_schedules)
