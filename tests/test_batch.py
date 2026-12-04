"""A Batch of populations gives exactly the runs of the separate Populations."""
from smart_rockets import Population, make_config
from smart_rockets.batch import Batch


def test_batch_equals_separate_runs():
    cfgs = [make_config(population_size=12), make_config(population_size=8, novelty_weight=0.0),
            make_config(population_size=10, random_start=True)]
    batch = Batch(cfgs, seeds=[1, 2, 3])
    batch.run(3)
    for cfg, seed, history in zip(cfgs, [1, 2, 3], batch.histories()):
        assert Population(cfg, seed).run(3) == history
