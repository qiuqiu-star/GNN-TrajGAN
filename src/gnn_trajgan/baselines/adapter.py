from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from gnn_trajgan.evaluation.metrics import (
    fit_transition_time_model,
    histogram_jsd,
    nearest_mean_hausdorff_km,
    paired_mean_hausdorff_km,
    positionwise_mutual_information,
    segment_frequency_jsd,
    synthetic_durations_seconds,
    trajectory_lengths_km,
    transition_valid_rate,
)
from gnn_trajgan.utils.config import project_root, resolve_path
from gnn_trajgan.utils.serialization import json_safe


def load_sequences(path: str | Path) -> torch.Tensor:
    path = Path(path)
    if path.suffix == ".npy":
        value = torch.from_numpy(np.load(path))
    elif path.suffix in {".pt", ".pth"}:
        loaded = torch.load(path, map_location="cpu", weights_only=False)
        if isinstance(loaded, torch.Tensor):
            value = loaded
        elif isinstance(loaded, dict):
            for key in ["synthetic_sequences", "sequences", "trajectories"]:
                if key in loaded:
                    value = torch.as_tensor(loaded[key])
                    break
            else:
                raise KeyError("PT file must contain synthetic_sequences, sequences, or trajectories")
        else:
            raise TypeError("Unsupported PT payload")
    elif path.suffix == ".csv":
        frame = pd.read_csv(path)
        if {"trajectory_id", "position", "segment_id"}.issubset(frame.columns):
            pivot = frame.pivot(index="trajectory_id", columns="position", values="segment_id").sort_index()
            value = torch.tensor(pivot.to_numpy(), dtype=torch.long)
        else:
            value = torch.tensor(frame.to_numpy(), dtype=torch.long)
    else:
        raise ValueError("Supported sequence formats are .pt, .pth, .npy, and .csv")
    if value.ndim != 2:
        raise ValueError("Synthetic sequences must be a two-dimensional [N,T] array")
    return value.long()


def evaluate_external(
    reference_checkpoint: str | Path,
    synthetic_path: str | Path,
    method_name: str,
    epsilon: float,
    seed: int,
    protocol: str,
    hour_path: str | Path | None = None,
) -> dict:
    checkpoint = torch.load(reference_checkpoint, map_location="cpu", weights_only=False)
    cfg = checkpoint["config"]
    processed_path = resolve_path(cfg["dataset"]["processed_file"])
    payload = torch.load(processed_path, map_location="cpu", weights_only=False)
    test_indices = checkpoint["test_indices"]
    real = payload["traj_sequences"][test_indices]
    real_hours = payload["hour_sequences"][test_indices]
    real_duration = payload["duration_seconds"][test_indices].numpy()
    synthetic = load_sequences(synthetic_path)
    if len(synthetic) != len(real) or synthetic.shape[1] != real.shape[1]:
        raise ValueError(
            f"External sequences have shape {tuple(synthetic.shape)}, expected {tuple(real.shape)}"
        )
    if synthetic.min() < 0 or synthetic.max() >= int(payload["num_segments"]):
        raise ValueError("External sequence contains a segment ID outside the reference road graph")
    generated_hours = load_sequences(hour_path) if hour_path else real_hours
    if generated_hours.shape != synthetic.shape:
        raise ValueError("Hour sequence shape must match synthetic trajectory shape")

    segment_lengths = payload["segment_lengths_m"]
    real_lengths = trajectory_lengths_km(real, segment_lengths)
    synthetic_lengths = trajectory_lengths_km(synthetic, segment_lengths)
    time_model = fit_transition_time_model(payload, checkpoint["train_indices"])
    synthetic_duration = synthetic_durations_seconds(synthetic, generated_hours, segment_lengths, time_model)
    bins = int(cfg["evaluation"].get("histogram_bins", 40))
    hausdorff = (
        paired_mean_hausdorff_km(real, synthetic, payload["segment_centroids_lonlat"])
        if protocol == "paired_conditioned"
        else nearest_mean_hausdorff_km(real, synthetic, payload["segment_centroids_lonlat"])
    )
    result = {
        "schema_version": 2,
        "dataset": cfg["dataset"]["name"],
        "variant": method_name,
        "seed": int(seed),
        "evaluation_protocol": protocol,
        "epsilon_target": float(epsilon),
        "source_type": "external_baseline_output",
        "source_file": str(synthetic_path),
        "hausdorff_km": hausdorff,
        "mutual_information": positionwise_mutual_information(real, synthetic),
        "jsd_segment_frequency": segment_frequency_jsd(real, synthetic, int(payload["num_segments"])),
        "jsd_trip_length": histogram_jsd(real_lengths, synthetic_lengths, bins),
        "jsd_trip_duration": histogram_jsd(real_duration, synthetic_duration, bins),
        "transition_valid_rate": transition_valid_rate(synthetic, payload["candidate_neighbors"]),
        "num_test_trajectories": int(len(real)),
        "metric_definition_version": "2.0",
    }
    output = project_root() / "outputs" / "results" / f"external_{method_name}_{cfg['dataset']['name']}_eps{epsilon:g}_seed{seed}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(json_safe(result), indent=2), encoding="utf-8")
    print(json.dumps(json_safe(result), indent=2))
    print(f"Saved: {output}")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference-checkpoint", required=True)
    parser.add_argument("--synthetic", required=True)
    parser.add_argument("--method-name", required=True)
    parser.add_argument("--epsilon", required=True, type=float)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--protocol", default="paired_conditioned", choices=["paired_conditioned", "independent"])
    parser.add_argument("--hour-sequences")
    args = parser.parse_args()
    evaluate_external(
        args.reference_checkpoint, args.synthetic, args.method_name,
        args.epsilon, args.seed, args.protocol, args.hour_sequences,
    )


if __name__ == "__main__":
    main()
