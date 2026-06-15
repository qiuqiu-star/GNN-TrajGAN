from __future__ import annotations

import math
from collections import defaultdict
from typing import Any, Iterable, Sequence

import numpy as np
import torch
from pyproj import CRS, Transformer
from shapely import wkt
from shapely.geometry import LineString
from shapely.ops import transform as shapely_transform

Edge = tuple[Any, Any, Any]


def edge_geometry(graph, edge: Edge) -> LineString:
    u, v, key = edge
    data = graph.get_edge_data(u, v, key)
    geometry = data.get("geometry")
    if isinstance(geometry, str):
        geometry = wkt.loads(geometry)
    if geometry is None:
        geometry = LineString(
            [
                (float(graph.nodes[u]["x"]), float(graph.nodes[u]["y"])),
                (float(graph.nodes[v]["x"]), float(graph.nodes[v]["y"])),
            ]
        )
    if not isinstance(geometry, LineString):
        geometry = LineString(geometry.coords)
    return geometry


def parse_lane_count(value) -> float:
    if value is None:
        return 1.0
    if isinstance(value, (list, tuple)):
        values = [parse_lane_count(item) for item in value]
        return float(np.nanmean(values)) if values else 1.0
    text = str(value).replace(";", "|").split("|")[0].strip()
    try:
        return max(float(text), 1.0)
    except ValueError:
        return 1.0


def curvature(geometry: LineString) -> float:
    coordinates = list(geometry.coords)
    if len(coordinates) < 3:
        return 0.0
    total_angle = 0.0
    for a, b, c in zip(coordinates[:-2], coordinates[1:-1], coordinates[2:]):
        first = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
        second = np.asarray(c, dtype=float) - np.asarray(b, dtype=float)
        n1, n2 = np.linalg.norm(first), np.linalg.norm(second)
        if n1 < 1e-9 or n2 < 1e-9:
            continue
        cosine = np.clip(np.dot(first, second) / (n1 * n2), -1.0, 1.0)
        total_angle += abs(math.pi - math.acos(cosine))
    return total_angle / max(float(geometry.length), 1.0)


def _zscore(values: Sequence[float]) -> torch.Tensor:
    tensor = torch.tensor(values, dtype=torch.float32)
    return (tensor - tensor.mean()) / tensor.std(unbiased=False).clamp_min(1e-6)


def select_segment_edges(graph, matched_edges: Iterable[Edge], scope: str = "full_osm") -> list[Edge]:
    matched = set(matched_edges)
    if scope == "full_osm":
        edges = {(u, v, key) for u, v, key in graph.edges(keys=True)}
    elif scope == "matched_plus_one_hop":
        edges = set(matched)
        for u, v, key in list(matched):
            edges.update((v, next_v, next_key) for _, next_v, next_key in graph.out_edges(v, keys=True))
            edges.update((prev_u, u, prev_key) for prev_u, _, prev_key in graph.in_edges(u, keys=True))
    elif scope == "matched_only":
        edges = matched
    else:
        raise ValueError("road_graph_scope must be full_osm, matched_plus_one_hop, or matched_only")
    if not matched.issubset(edges):
        raise RuntimeError("Selected road graph does not contain every matched road segment")
    return sorted(edges, key=lambda edge: tuple(map(str, edge)))


def build_segment_graph(graph, selected_edges: Iterable[Edge]):
    edges = list(selected_edges)
    edge_to_id = {edge: index for index, edge in enumerate(edges)}
    id_to_edge = {index: edge for edge, index in edge_to_id.items()}
    candidates: dict[int, list[int]] = defaultdict(list)
    gat_src: list[int] = []
    gat_dst: list[int] = []
    for index, (_, v, _) in id_to_edge.items():
        gat_src.append(index)
        gat_dst.append(index)
        for _, next_v, next_key in graph.out_edges(v, keys=True):
            next_edge = (v, next_v, next_key)
            if next_edge in edge_to_id:
                next_id = edge_to_id[next_edge]
                candidates[index].append(next_id)
                gat_src.append(index)
                gat_dst.append(next_id)
        if not candidates[index]:
            candidates[index].append(index)
        candidates[index] = sorted(set(candidates[index]))
    edge_index = torch.tensor([gat_src, gat_dst], dtype=torch.long)
    return edge_to_id, id_to_edge, dict(candidates), edge_index


def build_segment_features(graph, id_to_edge: dict[int, Edge]) -> dict:
    graph_crs = CRS.from_user_input(graph.graph["crs"])
    to_wgs84 = Transformer.from_crs(graph_crs, "EPSG:4326", always_xy=True)
    lengths: list[float] = []
    curves: list[float] = []
    lanes: list[float] = []
    longitudes: list[float] = []
    latitudes: list[float] = []
    polylines: list[list[tuple[float, float]]] = []
    for index in range(len(id_to_edge)):
        edge = id_to_edge[index]
        u, v, key = edge
        data = graph.get_edge_data(u, v, key)
        geometry = edge_geometry(graph, edge)
        length = float(data.get("length", geometry.length))
        center = geometry.interpolate(0.5, normalized=True)
        longitude, latitude = to_wgs84.transform(center.x, center.y)
        geographic_geometry = shapely_transform(to_wgs84.transform, geometry)
        lengths.append(length)
        curves.append(curvature(geometry))
        lanes.append(parse_lane_count(data.get("lanes")))
        longitudes.append(float(longitude))
        latitudes.append(float(latitude))
        polylines.append([(float(x), float(y)) for x, y in geographic_geometry.coords])
    features = torch.stack(
        [
            _zscore([math.log1p(value) for value in lengths]),
            _zscore(curves),
            _zscore(lanes),
            _zscore(longitudes),
            _zscore(latitudes),
        ],
        dim=1,
    )
    return {
        "node_features": features,
        "segment_lengths_m": torch.tensor(lengths, dtype=torch.float32),
        "segment_centroids_lonlat": torch.tensor(list(zip(longitudes, latitudes)), dtype=torch.float64),
        "segment_polylines_lonlat": polylines,
        "feature_names": ["log_length", "curvature", "lane_count", "centroid_lon", "centroid_lat"],
    }
