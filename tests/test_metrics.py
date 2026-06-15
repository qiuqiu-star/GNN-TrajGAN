import numpy as np
import torch

from gnn_trajgan.evaluation.metrics import (
    histogram_jsd,
    positionwise_mutual_information,
    segment_frequency_jsd,
    transition_valid_rate,
)


def test_identical_jsd_is_zero():
    sequence = torch.tensor([[0, 1, 2], [1, 2, 0]])
    assert segment_frequency_jsd(sequence, sequence, 3) < 1e-12
    assert histogram_jsd(np.array([1, 2, 3]), np.array([1, 2, 3])) < 1e-12


def test_valid_rate():
    sequence = torch.tensor([[0, 1, 2]])
    neighbors = {0: [1], 1: [2], 2: [2]}
    assert transition_valid_rate(sequence, neighbors) == 1.0


def test_positionwise_mi_is_nonnegative():
    first = torch.tensor([[0, 1], [1, 0], [0, 1], [1, 0]])
    second = first.clone()
    assert positionwise_mutual_information(first, second) > 0
