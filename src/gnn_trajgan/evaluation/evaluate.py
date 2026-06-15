from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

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
from gnn_trajgan.models.model import GNNTrajGAN
from gnn_trajgan.training.dataset import TrajectoryTensorDataset, build_neighbor_tensors
from gnn_trajgan.training.privacy import ConditionPrior
from gnn_trajgan.utils.config import project_root, resolve_path
from gnn_trajgan.utils.runtime import configure_cpu_threads
from gnn_trajgan.utils.seed import set_seed
from gnn_trajgan.utils.serialization import json_safe


def load_model(checkpoint_path: str | Path, payload: dict, device: torch.device):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model_cfg = checkpoint["config"]["model"]
    neighbor_ids, neighbor_mask = build_neighbor_tensors(
        payload["candidate_neighbors"],
        int(payload["num_segments"]),
        int(model_cfg["max_candidates"]),
        allow_truncation=bool(model_cfg.get("allow_candidate_truncation", False)),
    )
    privacy_mode = checkpoint["privacy"]["mode"]
    model = GNNTrajGAN(
        int(payload["num_segments"]),
        neighbor_ids,
        neighbor_mask,
        model_cfg,
        checkpoint["variant"],
        dp_compatible=privacy_mode != "disabled",
    )
    states = checkpoint["component_states"]
    model.generator.load_state_dict(states["generator"])
    model.discriminator.load_state_dict(states["discriminator"])
    if model.gat_encoder is not None:
        model.gat_encoder.load_state_dict(states["gat_encoder"])
    if model.topology_embedding is not None:
        model.topology_embedding.load_state_dict(states["topology_embedding"])
    return model.to(device), checkpoint


def evaluate(
    checkpoint_path: str | Path,
    batch_size: int = 64,
    protocol: str | None = None,
) -> dict:
    configure_cpu_threads()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    raw_checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    set_seed(int(raw_checkpoint["seed"]) + 1000)
    cfg = raw_checkpoint["config"]
    protocol = protocol or cfg["evaluation"]["protocol"]
    if protocol not in {"paired_conditioned", "independent"}:
        raise ValueError("protocol must be paired_conditioned or independent")
    processed_path = resolve_path(cfg["dataset"]["processed_file"])
    payload = torch.load(processed_path, map_location="cpu", weights_only=False)
    model, checkpoint = load_model(checkpoint_path, payload, device)
    model.eval()
    test_dataset = TrajectoryTensorDataset(payload, checkpoint["test_indices"])
    loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    node_features = payload["node_features"].to(device)
    edge_index = payload["edge_index"].to(device)
    prior = ConditionPrior.from_state_dict(checkpoint["condition_prior"])

    real_batches, fake_batches, hour_batches, duration_batches = [], [], [], []
    with torch.no_grad():
        road_embeddings = model.road_embeddings(node_features, edge_index)
        for batch in tqdm(loader, desc=f"Evaluating ({protocol})"):
            real = batch["traj"].to(device)
            real_hour = batch["hour"].to(device)
            real_day = batch["day"].to(device)
            if protocol == "paired_conditioned":
                start, generated_hour, generated_day = real[:, 0], real_hour, real_day
            else:
                start, generated_hour, generated_day = prior.sample(real.size(0), real.size(1), device)
            fake = model.generator.generate_hard(
                start,
                generated_hour,
                generated_day,
                road_embeddings,
                real.size(1),
                sample=bool(cfg["evaluation"].get("sample_generation", True)),
            )
            real_batches.append(real.cpu())
            fake_batches.append(fake.cpu())
            hour_batches.append(generated_hour.cpu())
            duration_batches.append(batch["duration"].cpu())

    real = torch.cat(real_batches)
    synthetic = torch.cat(fake_batches)
    generated_hours = torch.cat(hour_batches)
    real_duration = torch.cat(duration_batches).numpy()
    segment_lengths = payload["segment_lengths_m"]
    real_lengths = trajectory_lengths_km(real, segment_lengths)
    synthetic_lengths = trajectory_lengths_km(synthetic, segment_lengths)
    time_model = fit_transition_time_model(payload, checkpoint["train_indices"])
    synthetic_duration = synthetic_durations_seconds(
        synthetic, generated_hours, segment_lengths, time_model
    )
    bins = int(cfg["evaluation"].get("histogram_bins", 40))
    hausdorff = (
        paired_mean_hausdorff_km(real, synthetic, payload["segment_centroids_lonlat"])
        if protocol == "paired_conditioned"
        else nearest_mean_hausdorff_km(real, synthetic, payload["segment_centroids_lonlat"])
    )
    results = {
        "schema_version": 2,
        "dataset": cfg["dataset"]["name"],
        "variant": checkpoint["variant"],
        "seed": checkpoint["seed"],
        "evaluation_protocol": protocol,
        "privacy_mode": checkpoint["privacy"]["mode"],
        "epsilon_target": checkpoint["privacy"]["target_epsilon"],
        "epsilon_spent_upper_bound": checkpoint["privacy"]["total_epsilon_upper_bound"],
        "delta_target": checkpoint["privacy"]["target_delta"],
        "adjacency_unit": checkpoint["privacy"].get("adjacency_unit", "one trajectory"),
        "end_to_end_dp_claim_supported": checkpoint["privacy"]["end_to_end_dp_claim_supported"],
        "hausdorff_km": hausdorff,
        "mutual_information": positionwise_mutual_information(real, synthetic),
        "jsd_segment_frequency": segment_frequency_jsd(real, synthetic, int(payload["num_segments"])),
        "jsd_trip_length": histogram_jsd(real_lengths, synthetic_lengths, bins=bins),
        "jsd_trip_duration": histogram_jsd(real_duration, synthetic_duration, bins=bins),
        "transition_valid_rate": transition_valid_rate(synthetic, payload["candidate_neighbors"]),
        "num_test_trajectories": int(real.size(0)),
        "metric_definition_version": "2.0",
        "notes": {
            "MI": "mean empirical mutual information of road-segment IDs at corresponding positions",
            "HD_paired": "mean paired trajectory Hausdorff distance for paired_conditioned",
            "HD_independent": "mean nearest-real Hausdorff distance after start-location shortlisting",
            "duration": "synthetic transition-time estimates are fitted only on training trajectories",
        },
    }
    output_dir = project_root() / "outputs" / "results"
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / f"{Path(checkpoint_path).stem}_{protocol}_evaluation.json"
    output.write_text(json.dumps(json_safe(results), indent=2, allow_nan=False), encoding="utf-8")
    if bool(cfg["evaluation"].get("save_generated_sequences", False)):
        generated_path = project_root() / "outputs" / "generated" / f"{Path(checkpoint_path).stem}_{protocol}.pt"
        generated_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "synthetic_sequences": synthetic,
                "generated_hour_sequences": generated_hours,
                "protocol": protocol,
            },
            generated_path,
        )
    print(json.dumps(json_safe(results), indent=2, allow_nan=False))
    print(f"Saved: {output}")
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--protocol", choices=["paired_conditioned", "independent"])
    args = parser.parse_args()
    evaluate(args.checkpoint, args.batch_size, args.protocol)


if __name__ == "__main__":
    main()
