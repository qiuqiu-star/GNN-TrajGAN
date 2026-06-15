from __future__ import annotations

import math
from collections import defaultdict

import numpy as np
import torch
from scipy.spatial.distance import jensenshannon
from sklearn.metrics import mutual_info_score


def transition_valid_rate(sequences: torch.Tensor, candidate_neighbors: dict) -> float:
    normalized = {int(k): {int(v) for v in values} for k, values in candidate_neighbors.items()}
    valid = total = 0
    for sequence in sequences.detach().cpu().numpy():
        for current, following in zip(sequence[:-1], sequence[1:]):
            total += 1
            valid += int(int(following) in normalized.get(int(current), set()))
    return valid / total if total else 0.0


def positionwise_mutual_information(real: torch.Tensor, synthetic: torch.Tensor) -> float:
    """Mean empirical MI between road IDs at corresponding sequence positions."""
    real_np = real.detach().cpu().numpy()
    synthetic_np = synthetic.detach().cpu().numpy()
    count = min(len(real_np), len(synthetic_np))
    if count == 0:
        return 0.0
    width = min(real_np.shape[1], synthetic_np.shape[1])
    return float(np.mean([
        mutual_info_score(real_np[:count, position], synthetic_np[:count, position])
        for position in range(width)
    ]))


def _jsd_from_probabilities(first: np.ndarray, second: np.ndarray) -> float:
    first = np.asarray(first, dtype=float) + 1e-12
    second = np.asarray(second, dtype=float) + 1e-12
    first /= first.sum()
    second /= second.sum()
    return float(jensenshannon(first, second, base=2.0) ** 2)


def segment_frequency_jsd(real: torch.Tensor, synthetic: torch.Tensor, num_segments: int) -> float:
    first = np.bincount(real.detach().cpu().numpy().reshape(-1), minlength=num_segments)
    second = np.bincount(synthetic.detach().cpu().numpy().reshape(-1), minlength=num_segments)
    return _jsd_from_probabilities(first, second)


def histogram_jsd(real_values: np.ndarray, synthetic_values: np.ndarray, bins: int = 40) -> float:
    real_values = np.asarray(real_values, dtype=float)
    synthetic_values = np.asarray(synthetic_values, dtype=float)
    combined = np.concatenate([real_values[np.isfinite(real_values)], synthetic_values[np.isfinite(synthetic_values)]])
    if not len(combined):
        return 0.0
    low, high = float(np.min(combined)), float(np.max(combined))
    if high <= low:
        return 0.0
    edges = np.linspace(low, high, int(bins) + 1)
    first, _ = np.histogram(real_values, bins=edges)
    second, _ = np.histogram(synthetic_values, bins=edges)
    return _jsd_from_probabilities(first, second)


def trajectory_lengths_km(sequences: torch.Tensor, segment_lengths_m: torch.Tensor) -> np.ndarray:
    values = segment_lengths_m.detach().cpu()[sequences.detach().cpu()].sum(dim=1) / 1000.0
    return values.numpy()


def fit_transition_time_model(payload: dict, training_indices: torch.Tensor) -> dict:
    """Fit transition-time medians using training trajectories only."""
    trajectories = payload["traj_sequences"][training_indices].cpu().numpy()
    timestamps = payload["timestamp_sequences"][training_indices].cpu().numpy()
    hours = payload["hour_sequences"][training_indices].cpu().numpy()
    by_segment_hour: dict[tuple[int, int], list[float]] = defaultdict(list)
    by_segment: dict[int, list[float]] = defaultdict(list)
    all_values: list[float] = []
    for trajectory, time_sequence, hour_sequence in zip(trajectories, timestamps, hours):
        for position in range(len(trajectory) - 1):
            duration = float(time_sequence[position + 1] - time_sequence[position])
            if not 0 < duration <= 3600:
                continue
            segment = int(trajectory[position])
            hour = int(hour_sequence[position])
            by_segment_hour[(segment, hour)].append(duration)
            by_segment[segment].append(duration)
            all_values.append(duration)
    global_median = float(np.median(all_values)) if all_values else 15.0
    return {
        "segment_hour": {key: float(np.median(values)) for key, values in by_segment_hour.items()},
        "segment": {key: float(np.median(values)) for key, values in by_segment.items()},
        "global": global_median,
    }


def synthetic_durations_seconds(
    sequences: torch.Tensor,
    hour_sequences: torch.Tensor,
    segment_lengths_m: torch.Tensor,
    model: dict,
) -> np.ndarray:
    sequences_np = sequences.detach().cpu().numpy()
    hours_np = hour_sequences.detach().cpu().numpy()
    lengths = segment_lengths_m.detach().cpu().numpy()
    durations = []
    for sequence, hours in zip(sequences_np, hours_np):
        total = 0.0
        for position in range(len(sequence) - 1):
            segment, hour = int(sequence[position]), int(hours[position])
            estimate = model["segment_hour"].get(
                (segment, hour), model["segment"].get(segment, model["global"])
            )
            # Guard against extreme sparse estimates using a plausible speed fallback.
            fallback = float(lengths[segment]) / 8.0
            total += float(np.clip(estimate, max(1.0, fallback / 4.0), max(estimate, fallback * 4.0, 1.0)))
        durations.append(max(total, 1.0))
    return np.asarray(durations, dtype=float)


def _haversine_matrix_km(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    latitude_first = np.radians(first[:, 1])[:, None]
    longitude_first = np.radians(first[:, 0])[:, None]
    latitude_second = np.radians(second[:, 1])[None, :]
    longitude_second = np.radians(second[:, 0])[None, :]
    delta_latitude = latitude_second - latitude_first
    delta_longitude = longitude_second - longitude_first
    h = (
        np.sin(delta_latitude / 2) ** 2
        + np.cos(latitude_first) * np.cos(latitude_second) * np.sin(delta_longitude / 2) ** 2
    )
    return 2 * 6371.0088 * np.arcsin(np.sqrt(np.clip(h, 0, 1)))


def trajectory_hausdorff_km(real_sequence: np.ndarray, synthetic_sequence: np.ndarray, centroids: np.ndarray) -> float:
    first = centroids[real_sequence]
    second = centroids[synthetic_sequence]
    distances = _haversine_matrix_km(first, second)
    return float(max(distances.min(axis=1).max(), distances.min(axis=0).max()))


def paired_mean_hausdorff_km(real: torch.Tensor, synthetic: torch.Tensor, centroids: torch.Tensor) -> float:
    real_np = real.detach().cpu().numpy()
    synthetic_np = synthetic.detach().cpu().numpy()
    center_np = centroids.detach().cpu().numpy()
    count = min(len(real_np), len(synthetic_np))
    return float(np.mean([
        trajectory_hausdorff_km(real_np[index], synthetic_np[index], center_np)
        for index in range(count)
    ])) if count else 0.0


def nearest_mean_hausdorff_km(
    real: torch.Tensor,
    synthetic: torch.Tensor,
    centroids: torch.Tensor,
    shortlist: int = 20,
) -> float:
    """Match each synthetic trajectory to nearby real starts, then compute HD."""
    real_np = real.detach().cpu().numpy()
    synthetic_np = synthetic.detach().cpu().numpy()
    center_np = centroids.detach().cpu().numpy()
    if not len(real_np) or not len(synthetic_np):
        return 0.0
    real_start = center_np[real_np[:, 0]]
    synthetic_start = center_np[synthetic_np[:, 0]]
    start_distance = _haversine_matrix_km(synthetic_start, real_start)
    k = min(int(shortlist), len(real_np))
    values = []
    for index, synthetic_sequence in enumerate(synthetic_np):
        candidates = np.argpartition(start_distance[index], k - 1)[:k]
        values.append(min(
            trajectory_hausdorff_km(real_np[candidate], synthetic_sequence, center_np)
            for candidate in candidates
        ))
    return float(np.mean(values))
