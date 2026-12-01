import numpy as np

from notise.metrics import prediction_gain_db
from notise.modeling.baselines import linear_gain_db
from notise.synthetic import pink_noise, sine, white_noise

N = 100_000


def rng():
    return np.random.default_rng(0)


def test_perfect_prediction_has_huge_gain():
    x = white_noise(1000, rng())
    assert prediction_gain_db(x, x + 1e-6) > 100


def test_white_noise_is_unpredictable():
    for h in (1, 8, 48):
        assert abs(linear_gain_db(white_noise(N, rng()), 32, h)) < 0.1


def test_sine_is_highly_predictable():
    r = rng()
    x = sine(N, 16000, 440, r) + 1e-3 * r.standard_normal(N)
    assert linear_gain_db(x, 32, 8) > 40


def test_pink_noise_is_predictable_and_decays_with_horizon():
    x = pink_noise(N, rng())
    near, far = linear_gain_db(x, 32, 1), linear_gain_db(x, 32, 48)
    assert near > 3
    assert far < near
