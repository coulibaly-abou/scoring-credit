from __future__ import annotations

import random

import numpy as np

from scoring.reproducibility import make_rng, set_global_seed


def test_global_seed_is_deterministic() -> None:
    set_global_seed(42)
    first = (random.random(), np.random.rand())  # noqa: NPY002
    set_global_seed(42)
    assert (random.random(), np.random.rand()) == first  # noqa: NPY002


def test_make_rng_is_deterministic_and_independent() -> None:
    assert make_rng(1).random() == make_rng(1).random()
    assert make_rng(1).random() != make_rng(2).random()
