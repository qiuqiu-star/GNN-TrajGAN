import math

import torch

from gnn_trajgan.training.privacy import automatic_delta, build_condition_prior


def _payload():
    return {
        "num_segments": 4,
        "traj_sequences": torch.tensor([[0, 1], [0, 2], [1, 3], [2, 3]]),
        "hour_sequences": torch.tensor([[8, 8], [8, 8], [9, 9], [10, 10]]),
        "day_sequences": torch.tensor([[1, 1], [1, 1], [2, 2], [3, 3]]),
    }


def test_automatic_delta_is_below_inverse_n():
    assert 0 < automatic_delta(1000) < 1 / 1000


def test_private_prior_is_normalized_and_reproducible():
    indices = torch.arange(4)
    first = build_condition_prior(_payload(), indices, epsilon=1.0, delta=1e-6, seed=7)
    second = build_condition_prior(_payload(), indices, epsilon=1.0, delta=1e-6, seed=7)
    assert first.private
    assert torch.allclose(first.start_probabilities, second.start_probabilities)
    assert math.isclose(float(first.start_probabilities.sum()), 1.0, rel_tol=1e-6)
    assert math.isclose(float(first.hour_probabilities.sum()), 1.0, rel_tol=1e-6)
