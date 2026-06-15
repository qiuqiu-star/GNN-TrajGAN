from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import torch
from tqdm import tqdm

from gnn_trajgan.data.map_matching import HMMMapMatcher
from gnn_trajgan.data.road_graph import build_segment_features, build_segment_graph, select_segment_edges
from gnn_trajgan.utils.config import load_config, resolve_path


def sliding_windows(edges, times, length: int, stride: int):
    if len(edges) < length:
        return
    for start in range(0, len(edges) - length + 1, stride):
        yield edges[start : start + length], times[start : start + length]


def build_dataset(config_path: str | Path) -> Path:
    try:
        import osmnx as ox
    except ImportError as exc:
        raise ImportError("Dataset construction requires osmnx. Install with: pip install -e '.[geo]'") from exc
    cfg = load_config(config_path)
    dataset, map_cfg, model_cfg = cfg["dataset"], cfg["map_matching"], cfg["model"]
    points_path = resolve_path(dataset["cleaned_points"])
    graph_path = resolve_path(dataset["graph_file"])
    output_path = resolve_path(dataset["processed_file"])
    if not points_path.exists():
        raise FileNotFoundError(f"Cleaned points not found: {points_path}")
    if not graph_path.exists():
        raise FileNotFoundError(f"OSM graph not found: {graph_path}")

    frame = pd.read_csv(points_path, parse_dates=["timestamp"]).sort_values(["traj_id", "point_idx"])
    graph = ox.load_graphml(graph_path)
    matcher = HMMMapMatcher(
        graph,
        candidate_k=int(map_cfg["candidate_k"]),
        search_radius_m=float(map_cfg["search_radius_m"]),
        sigma_z=float(map_cfg["sigma_z"]),
        beta=float(map_cfg["beta"]),
        max_route_distance_m=float(map_cfg["max_route_distance_m"]),
    )

    raw_windows = []
    used_edges = set()
    failed = 0
    grouped = frame.groupby("traj_id")
    for _, group in tqdm(grouped, total=frame["traj_id"].nunique(), desc="HMM map matching"):
        group = group.sort_values("point_idx")
        times = [pd.Timestamp(value) for value in group["timestamp"].tolist()]
        try:
            sparse = matcher.match(group["lon"].to_numpy(), group["lat"].to_numpy())
            edges, edge_times = matcher.expand_with_timestamps(sparse, times)
        except Exception:
            failed += 1
            continue
        compact_edges, compact_times = [], []
        for edge, timestamp in zip(edges, edge_times):
            if not compact_edges or compact_edges[-1] != edge:
                compact_edges.append(edge)
                compact_times.append(timestamp)
        for window_edges, window_times in sliding_windows(
            compact_edges,
            compact_times,
            int(model_cfg["seq_len"]),
            int(model_cfg.get("window_stride", model_cfg["seq_len"])),
        ):
            raw_windows.append((window_edges, window_times))
            used_edges.update(window_edges)

    if not raw_windows:
        raise RuntimeError("No fixed-length map-matched windows were produced")
    scope = str(dataset.get("road_graph_scope", "full_osm"))
    selected_edges = select_segment_edges(graph, used_edges, scope=scope)
    edge_to_id, id_to_edge, candidates, edge_index = build_segment_graph(graph, selected_edges)
    segment_info = build_segment_features(graph, id_to_edge)

    trajectories, hours, days, timestamps, durations = [], [], [], [], []
    for edges, times in raw_windows:
        trajectories.append([edge_to_id[edge] for edge in edges])
        hours.append([pd.Timestamp(value).hour for value in times])
        days.append([pd.Timestamp(value).dayofweek for value in times])
        unix_times = [int(pd.Timestamp(value).timestamp()) for value in times]
        timestamps.append(unix_times)
        durations.append(max(unix_times[-1] - unix_times[0], 1))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": 2,
        "dataset_name": dataset["name"],
        "traj_sequences": torch.tensor(trajectories, dtype=torch.long),
        "hour_sequences": torch.tensor(hours, dtype=torch.long),
        "day_sequences": torch.tensor(days, dtype=torch.long),
        "timestamp_sequences": torch.tensor(timestamps, dtype=torch.long),
        "duration_seconds": torch.tensor(durations, dtype=torch.float32),
        "num_segments": len(id_to_edge),
        "edge_index": edge_index,
        "candidate_neighbors": candidates,
        "id_to_edge": id_to_edge,
        "road_graph_scope": scope,
        **segment_info,
    }
    torch.save(payload, output_path)
    print(f"Saved {len(trajectories)} windows and {len(id_to_edge)} segments to {output_path}")
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    build_dataset(args.config)


if __name__ == "__main__":
    main()
