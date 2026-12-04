"""Save / load a Population, including its random generator, so a resumed run continues
exactly as if it had never stopped."""
from pathlib import Path

import numpy as np

from .population import Population

DEFAULT_PATH = Path(__file__).resolve().parent.parent / "checkpoints" / "latest.npz"


def save(population, path=DEFAULT_PATH):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npz")       # write first, then rename: never half a file
    np.savez_compressed(tmp, **population.state())
    tmp.replace(path)
    return path


def load(path=DEFAULT_PATH):
    with np.load(path, allow_pickle=False) as z:
        return Population.from_state({k: z[k] for k in z.files})
