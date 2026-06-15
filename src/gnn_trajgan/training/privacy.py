from __future__ import annotations

import math
from dataclasses import dataclass

import torch


@dataclass
class ConditionPrior:
    start_probabilities: torch.Tensor
    hour_probabilities: torch.Tensor
    day_probabilities: torch.Tensor
    private: bool
    epsilon: float
    delta: float

    def sample(
        self,
        batch_size: int,
        sequence_length: int,
        device: torch.device,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        start = torch.multinomial(self.start_probabilities.to(device), batch_size, True, generator=generator)
        hour0 = torch.multinomial(self.hour_probabilities.to(device), batch_size, True, generator=generator)
        day0 = torch.multinomial(self.day_probabilities.to(device), batch_size, True, generator=generator)
        hours = hour0[:, None].expand(batch_size, sequence_length).clone()
        days = day0[:, None].expand(batch_size, sequence_length).clone()
        return start, hours, days

    def state_dict(self) -> dict:
        return {
            "start_probabilities": self.start_probabilities.cpu(),
            "hour_probabilities": self.hour_probabilities.cpu(),
            "day_probabilities": self.day_probabilities.cpu(),
            "private": self.private,
            "epsilon": self.epsilon,
            "delta": self.delta,
        }

    @classmethod
    def from_state_dict(cls, state: dict) -> "ConditionPrior":
        return cls(**state)


def _probabilities(counts: torch.Tensor) -> torch.Tensor:
    counts = counts.clamp_min(0.0) + 1e-6
    return counts / counts.sum()


def automatic_delta(num_training_trajectories: int) -> float:
    if num_training_trajectories < 2:
        raise ValueError("At least two training trajectories are required")
    return min(1e-5, 1.0 / (num_training_trajectories ** 1.1))


def gaussian_noise_std(sensitivity: float, epsilon: float, delta: float) -> float:
    if epsilon <= 0 or not 0 < delta < 1:
        raise ValueError("Gaussian mechanism requires epsilon>0 and 0<delta<1")
    return sensitivity * math.sqrt(2.0 * math.log(1.25 / delta)) / epsilon


def build_condition_prior(
    payload: dict,
    indices: torch.Tensor,
    epsilon: float = math.inf,
    delta: float = 0.0,
    seed: int = 0,
) -> ConditionPrior:
    trajectories = payload["traj_sequences"][indices]
    hours = payload["hour_sequences"][indices]
    days = payload["day_sequences"][indices]
    start_counts = torch.bincount(trajectories[:, 0], minlength=int(payload["num_segments"])).float()
    hour_counts = torch.bincount(hours[:, 0], minlength=24).float()
    day_counts = torch.bincount(days[:, 0], minlength=7).float()
    private = math.isfinite(epsilon)
    if private:
        if epsilon <= 0 or not 0 < delta < 1:
            raise ValueError("A private condition prior requires epsilon>0 and 0<delta<1")
        # One trajectory contributes one count to each of three histograms.
        sensitivity = math.sqrt(3.0)
        noise_std = gaussian_noise_std(sensitivity, epsilon, delta)
        random = torch.Generator().manual_seed(int(seed))
        start_counts += torch.randn(start_counts.shape, generator=random) * noise_std
        hour_counts += torch.randn(hour_counts.shape, generator=random) * noise_std
        day_counts += torch.randn(day_counts.shape, generator=random) * noise_std
    return ConditionPrior(
        _probabilities(start_counts),
        _probabilities(hour_counts),
        _probabilities(day_counts),
        private,
        float(epsilon),
        float(delta),
    )


def private_feature_mean(
    discriminator,
    data_loader,
    road_embeddings: torch.Tensor,
    feature_dim: int,
    clip_norm: float,
    epsilon: float,
    delta: float,
    device: torch.device,
    seed: int,
) -> torch.Tensor:
    """Release a per-trajectory clipped, Gaussian-noised mean feature vector."""
    total = torch.zeros(feature_dim, device=device)
    count = 0
    discriminator.eval()
    with torch.no_grad():
        for batch in data_loader:
            trajectories = batch["traj"].to(device)
            hours = batch["hour"].to(device)
            days = batch["day"].to(device)
            _, features = discriminator(trajectories, hours, days, road_embeddings)
            norms = features.norm(p=2, dim=1, keepdim=True).clamp_min(1e-12)
            clipped = features * (float(clip_norm) / norms).clamp(max=1.0)
            total += clipped.sum(dim=0)
            count += int(clipped.size(0))
    if count == 0:
        raise RuntimeError("Cannot release a feature mean from an empty data loader")
    mean = total / count
    # Conservative replace-one sensitivity of a clipped mean.
    sensitivity = 2.0 * float(clip_norm) / count
    standard_deviation = gaussian_noise_std(sensitivity, epsilon, delta)
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    noise = torch.randn(feature_dim, generator=generator).to(device) * standard_deviation
    return mean + noise
