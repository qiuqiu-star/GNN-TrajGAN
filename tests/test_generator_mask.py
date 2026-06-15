import torch

from gnn_trajgan.evaluation.metrics import transition_valid_rate
from gnn_trajgan.models.generator import TrajectoryGenerator


def _generator():
    neighbors = torch.tensor([[1, 0], [2, 0], [0, 0]], dtype=torch.long)
    mask = torch.tensor([[True, False], [True, False], [True, False]])
    return TrajectoryGenerator(3, 4, 2, 2, 4, 8, 1, neighbors, mask)


def test_hard_generation_uses_neighbors():
    generator = _generator()
    road = torch.randn(3, 4)
    start = torch.tensor([0])
    hour = torch.zeros(1, 4, dtype=torch.long)
    day = torch.zeros(1, 4, dtype=torch.long)
    sequence = generator.generate_hard(start, hour, day, road, 4, sample=False)
    assert sequence.tolist() == [[0, 1, 2, 0]]
    assert transition_valid_rate(sequence, {0: [1], 1: [2], 2: [0]}) == 1.0


def test_soft_generation_is_sparse_and_differentiable():
    generator = _generator()
    road = torch.randn(3, 4, requires_grad=True)
    start = torch.tensor([0, 1])
    hour = torch.zeros(2, 4, dtype=torch.long)
    day = torch.zeros(2, 4, dtype=torch.long)
    output = generator.generate_soft(start, hour, day, road, 4)
    assert output.candidate_probs.shape == (2, 4, 2)
    assert torch.allclose(output.candidate_probs.sum(-1), torch.ones(2, 4))
    loss = output.candidate_probs[..., 0].sum()
    loss.backward()
    assert any(parameter.grad is not None for parameter in generator.parameters())
