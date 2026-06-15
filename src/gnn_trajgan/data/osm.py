from __future__ import annotations

import argparse
from pathlib import Path

from gnn_trajgan.utils.config import load_config, resolve_path


def download_osm(config_path: str | Path, force: bool = False) -> Path:
    try:
        import osmnx as ox
    except ImportError as exc:
        raise ImportError("OSM download requires osmnx. Install with: pip install -e '.[geo]'") from exc
    cfg = load_config(config_path)
    dataset = cfg["dataset"]
    graph_path = resolve_path(dataset["graph_file"])
    graph_path.parent.mkdir(parents=True, exist_ok=True)
    if graph_path.exists() and not force:
        print(f"OSM graph already exists: {graph_path}")
        return graph_path

    bbox = dataset.get("bbox")
    if bbox:
        north, south, east, west = map(float, bbox)
        try:
            graph = ox.graph_from_bbox(north, south, east, west, network_type="drive", simplify=True)
        except TypeError:
            graph = ox.graph_from_bbox((west, south, east, north), network_type="drive", simplify=True)
        query = {"type": "bbox", "north": north, "south": south, "east": east, "west": west}
    else:
        graph = ox.graph_from_place(dataset["city"], network_type="drive", simplify=True)
        query = {"type": "place", "value": dataset["city"]}
    graph = ox.add_edge_speeds(graph)
    graph = ox.add_edge_travel_times(graph)
    projected = ox.project_graph(graph)
    ox.save_graphml(projected, graph_path)
    print(f"Saved projected drive graph: {graph_path}")
    return graph_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    download_osm(args.config, force=args.force)


if __name__ == "__main__":
    main()
