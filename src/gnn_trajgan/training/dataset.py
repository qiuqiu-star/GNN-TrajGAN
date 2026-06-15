from __future__ import annotations

import torch
from torch.utils.data import Dataset


class TrajectoryTensorDataset(Dataset):
    def __init__(self, payload: dict, indices: torch.Tensor):
        self.payload = payload
        self.indices = indices.long().clone()

    def __len__(self) -> int:
        return int(self.indices.numel())

    def __getitem__(self, item: int) -> dict:
        index = int(self.indices[item])
        return {
            "index": index,
            "traj": self.payload["traj_sequences"][index],
            "hour": self.payload["hour_sequences"][index],
            "day": self.payload["day_sequences"][index],
            "timestamps": self.payload["timestamp_sequences"][index],
            "duration": self.payload["duration_seconds"][index],
        }


def split_indices(size: int, ratio: float, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    if size < 2:
        raise ValueError("At least two trajectories are required for a train/test split")
    generator = torch.Generator().manual_seed(int(seed))
    permutation = torch.randperm(size, generator=generator)
    cut = min(max(int(size * ratio), 1), size - 1)
    return permutation[:cut], permutation[cut:]


def build_neighbor_tensors(
    candidate_neighbors: dict,
    num_segments: int,
    max_candidates: int,
    allow_truncation: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    normalized = {int(k): [int(v) for v in values] for k, values in candidate_neighbors.items()}
    actual_max = max((len(normalized.get(node, [])) for node in range(num_segments)), default=1)
    if actual_max > max_candidates and not allow_truncation:
        raise ValueError(
            f"Road graph requires {actual_max} candidates, but model.max_candidates={max_candidates}. "
            "Increase max_candidates; silent truncation would invalidate the road-connectivity guarantee."
        )
    ids = torch.zeros(num_segments, max_candidates, dtype=torch.long)
    mask = torch.zeros(num_segments, max_candidates, dtype=torch.bool)
    for node in range(num_segments):
        candidates = list(dict.fromkeys(normalized.get(node, [node])))
        if not candidates:
            candidates = [node]
        if any(candidate < 0 or candidate >= num_segments for candidate in candidates):
            raise ValueError(f"Invalid candidate ID for road segment {node}")
        candidates = candidates[:max_candidates]
        ids[node, : len(candidates)] = torch.tensor(candidates, dtype=torch.long)
        mask[node, : len(candidates)] = True
    return ids, mask
