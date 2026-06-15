import pytest

from gnn_trajgan.training.dataset import build_neighbor_tensors, split_indices


def test_split_is_deterministic_and_disjoint():
    first_train, first_test = split_indices(20, 0.75, 42)
    second_train, second_test = split_indices(20, 0.75, 42)
    assert first_train.equal(second_train)
    assert first_test.equal(second_test)
    assert not set(first_train.tolist()) & set(first_test.tolist())


def test_candidate_truncation_is_not_silent():
    with pytest.raises(ValueError):
        build_neighbor_tensors({0: [0, 1, 2], 1: [1], 2: [2]}, 3, 2)
