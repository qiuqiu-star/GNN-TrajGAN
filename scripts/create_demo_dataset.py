from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "demo" / "demo_segment_dataset.pt"


def main() -> None:
    rng = np.random.default_rng(42)
    num_segments, sequence_length, num_trajectories = 30, 20, 256
    candidates = {
        index: sorted({(index + 1) % num_segments, (index + 3) % num_segments})
        for index in range(num_segments)
    }
    source, destination = [], []
    for index in range(num_segments):
        source.append(index)
        destination.append(index)
        for following in candidates[index]:
            source.append(index)
            destination.append(following)
    edge_index = torch.tensor([source, destination], dtype=torch.long)
    node_features = torch.tensor(rng.normal(size=(num_segments, 5)), dtype=torch.float32)
    lengths = torch.tensor(rng.uniform(100, 500, size=num_segments), dtype=torch.float32)
    longitudes = 116.30 + np.arange(num_segments) * 0.001
    latitudes = 39.90 + np.sin(np.arange(num_segments) / 4) * 0.002
    centroids = torch.tensor(np.c_[longitudes, latitudes], dtype=torch.float64)
    polylines = [
        [(float(longitude - 0.0003), float(latitude)), (float(longitude + 0.0003), float(latitude))]
        for longitude, latitude in zip(longitudes, latitudes)
    ]

    trajectories, hours, days, timestamps, durations = [], [], [], [], []
    for index in range(num_trajectories):
        current = int(rng.integers(0, num_segments))
        sequence = [current]
        for _ in range(sequence_length - 1):
            current = int(rng.choice(candidates[current], p=[0.75, 0.25]))
            sequence.append(current)
        start = 1_700_000_000 + index * 300
        interval = int(rng.integers(20, 80))
        time_sequence = [start + interval * step for step in range(sequence_length)]
        trajectories.append(sequence)
        hours.append([int((timestamp // 3600) % 24) for timestamp in time_sequence])
        days.append([int((timestamp // 86400) % 7) for timestamp in time_sequence])
        timestamps.append(time_sequence)
        durations.append(time_sequence[-1] - time_sequence[0])

    payload = {
        "schema_version": 2,
        "dataset_name": "demo",
        "traj_sequences": torch.tensor(trajectories, dtype=torch.long),
        "hour_sequences": torch.tensor(hours, dtype=torch.long),
        "day_sequences": torch.tensor(days, dtype=torch.long),
        "timestamp_sequences": torch.tensor(timestamps, dtype=torch.long),
        "duration_seconds": torch.tensor(durations, dtype=torch.float32),
        "num_segments": num_segments,
        "edge_index": edge_index,
        "candidate_neighbors": candidates,
        "id_to_edge": {index: (index, (index + 1) % num_segments, 0) for index in range(num_segments)},
        "node_features": node_features,
        "segment_lengths_m": lengths,
        "segment_centroids_lonlat": centroids,
        "segment_polylines_lonlat": polylines,
        "feature_names": ["log_length", "curvature", "lane_count", "centroid_lon", "centroid_lat"],
        "road_graph_scope": "synthetic",
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, OUT)
    (OUT.parent / "README.md").write_text(
        "# Synthetic demo data\n\nThis deterministic payload validates software paths only. It contains no real users and must not be used to support article performance or privacy claims.\n",
        encoding="utf-8",
    )
    print(f"Saved demo dataset: {OUT}")


if __name__ == "__main__":
    main()
