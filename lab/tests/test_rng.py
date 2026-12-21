import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gpr_lab import rng

def test_same_seed_same_sequence():
    a = rng.Generator(2077).integers(20)
    b = rng.Generator(2077).integers(20)
    assert a == b

def test_different_seeds_different_sequences():
    a = rng.Generator(1).integers(20)
    b = rng.Generator(2).integers(20)
    assert a != b

def test_integers_are_on_64_bits():
    for value in rng.Generator(7).integers(200):
        assert 0 <= value <= (1 << 64) - 1

def test_floats_in_zero_one():
    for value in rng.Generator(7).floats(500):
        assert 0.0 <= value < 1.0

def test_floats_mean_close_to_one_half():
    values = rng.Generator(2077).floats(20000)
    mean = sum(values) / len(values)
    assert abs(mean - 0.5) < 0.01, mean

def test_zero_seed_accepted():
    g = rng.Generator(0)
    assert any(x != 0 for x in g.state)
    assert g.integer() != 0

def test_seed_beyond_64_bits_rejected():
    with pytest.raises(ValueError):
        rng.Generator(1 << 64)
    with pytest.raises(ValueError):
        rng.Generator(-1)

def test_splitmix64_is_deterministic():
    value_1, state_1 = rng.splitmix64(0)
    value_2, state_2 = rng.splitmix64(0)
    assert value_1 == value_2
    assert state_1 == state_2
    assert 0 <= value_1 <= (1 << 64) - 1

def test_rotate_left():
    assert rng._rotate_left(1, 1) == 2
    assert rng._rotate_left(1 << 63, 1) == 1
    assert rng._rotate_left(0, 45) == 0
