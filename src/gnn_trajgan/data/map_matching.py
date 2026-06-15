from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Sequence

import networkx as nx
import numpy as np
import pandas as pd
from pyproj import CRS, Transformer
from shapely import wkt
from shapely.geometry import LineString, Point
from shapely.strtree import STRtree

Edge = tuple[Any, Any, Any]


@dataclass(frozen=True)
class Candidate:
    edge_id: int
    emission_logp: float
    offset_m: float


class HMMMapMatcher:
    """HMM/Viterbi map matcher on a projected directed road graph.

    Emissions use point-to-edge distance. Transitions compare projected GPS
    displacement against network distance between projected positions on the
    candidate edges, including along-edge offsets.
    """

    def __init__(
        self,
        graph: nx.MultiDiGraph,
        candidate_k: int = 5,
        search_radius_m: float = 100.0,
        sigma_z: float = 20.0,
        beta: float = 50.0,
        max_route_distance_m: float = 6000.0,
    ) -> None:
        if graph.graph.get("crs") is None:
            raise ValueError("Road graph has no CRS; save a projected OSM graph")
        self.graph = graph
        self.candidate_k = int(candidate_k)
        self.search_radius_m = float(search_radius_m)
        self.sigma_z = float(sigma_z)
        self.beta = float(beta)
        self.max_route_distance_m = float(max_route_distance_m)
        self.id_to_edge: dict[int, Edge] = {}
        self.edge_to_id: dict[Edge, int] = {}
        self.edge_geometries: list[LineString] = []
        self.edge_lengths: list[float] = []
        self._build_index()
        self.transformer = Transformer.from_crs(
            "EPSG:4326", CRS.from_user_input(graph.graph["crs"]), always_xy=True
        )

    @staticmethod
    def _geometry(graph: nx.MultiDiGraph, u: Any, v: Any, data: dict) -> LineString:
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

    def _build_index(self) -> None:
        for edge_id, (u, v, key, data) in enumerate(self.graph.edges(keys=True, data=True)):
            edge = (u, v, key)
            geometry = self._geometry(self.graph, u, v, data)
            self.id_to_edge[edge_id] = edge
            self.edge_to_id[edge] = edge_id
            self.edge_geometries.append(geometry)
            self.edge_lengths.append(float(data.get("length", geometry.length)))
        if not self.edge_geometries:
            raise ValueError("Road graph contains no edges")
        self.spatial_index = STRtree(self.edge_geometries)

    def project_points(self, longitudes: Sequence[float], latitudes: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
        x, y = self.transformer.transform(longitudes, latitudes)
        return np.asarray(x, dtype=float), np.asarray(y, dtype=float)

    def _candidate_indices(self, point: Point) -> list[int]:
        queried = self.spatial_index.query(point.buffer(self.search_radius_m))
        indices = [int(value) for value in np.asarray(queried).reshape(-1)]
        if not indices:
            indices = [int(self.spatial_index.nearest(point))]
        ranked = sorted(indices, key=lambda idx: self.edge_geometries[idx].distance(point))
        return ranked[: self.candidate_k]

    def _get_candidates(self, x: float, y: float) -> list[Candidate]:
        point = Point(float(x), float(y))
        candidates: list[Candidate] = []
        for edge_id in self._candidate_indices(point):
            geometry = self.edge_geometries[edge_id]
            distance = float(geometry.distance(point))
            if distance <= self.search_radius_m or not candidates:
                projected = float(geometry.project(point))
                ratio = projected / max(float(geometry.length), 1e-9)
                offset = ratio * self.edge_lengths[edge_id]
                emission = -0.5 * (distance / max(self.sigma_z, 1e-9)) ** 2
                candidates.append(Candidate(edge_id, emission, offset))
        return candidates

    @lru_cache(maxsize=500_000)
    def _shortest_path_length(self, source: Any, target: Any) -> float:
        if source == target:
            return 0.0
        try:
            return float(nx.shortest_path_length(self.graph, source, target, weight="length"))
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            return math.inf

    def _transition_logp(self, previous: Candidate, current: Candidate, gps_distance_m: float) -> float:
        if previous.edge_id == current.edge_id and current.offset_m >= previous.offset_m:
            road_distance = current.offset_m - previous.offset_m
        else:
            _, previous_v, _ = self.id_to_edge[previous.edge_id]
            current_u, _, _ = self.id_to_edge[current.edge_id]
            middle = self._shortest_path_length(previous_v, current_u)
            if math.isinf(middle):
                return -math.inf
            road_distance = (
                max(self.edge_lengths[previous.edge_id] - previous.offset_m, 0.0)
                + middle
                + max(current.offset_m, 0.0)
            )
        if road_distance > self.max_route_distance_m:
            return -math.inf
        return -abs(road_distance - gps_distance_m) / max(self.beta, 1e-9)

    def match(self, longitudes: Sequence[float], latitudes: Sequence[float]) -> list[Edge]:
        if len(longitudes) != len(latitudes):
            raise ValueError("longitude and latitude arrays must have equal length")
        if not len(longitudes):
            return []
        x, y = self.project_points(longitudes, latitudes)
        candidate_steps = [self._get_candidates(px, py) for px, py in zip(x, y)]
        scores: list[dict[int, float]] = [
            {candidate.edge_id: candidate.emission_logp for candidate in candidate_steps[0]}
        ]
        lookups: list[dict[int, Candidate]] = [
            {candidate.edge_id: candidate for candidate in candidate_steps[0]}
        ]
        backpointers: list[dict[int, int | None]] = [
            {candidate.edge_id: None for candidate in candidate_steps[0]}
        ]
        for step in range(1, len(candidate_steps)):
            gps_distance = math.hypot(x[step] - x[step - 1], y[step] - y[step - 1])
            current_lookup = {candidate.edge_id: candidate for candidate in candidate_steps[step]}
            lookups.append(current_lookup)
            step_scores: dict[int, float] = {}
            step_back: dict[int, int | None] = {}
            for current_id, current in current_lookup.items():
                best_score = -math.inf
                best_previous: int | None = None
                for previous_id, previous_score in scores[-1].items():
                    transition = self._transition_logp(lookups[step - 1][previous_id], current, gps_distance)
                    value = previous_score + transition + current.emission_logp
                    if value > best_score:
                        best_score, best_previous = value, previous_id
                if best_previous is None:
                    best_previous = max(scores[-1], key=scores[-1].get)
                    best_score = scores[-1][best_previous] - 1e6 + current.emission_logp
                step_scores[current_id] = best_score
                step_back[current_id] = best_previous
            scores.append(step_scores)
            backpointers.append(step_back)

        current_id = max(scores[-1], key=scores[-1].get)
        edge_ids = [current_id]
        for step in range(len(scores) - 1, 0, -1):
            previous = backpointers[step][current_id]
            if previous is None:
                break
            current_id = previous
            edge_ids.append(current_id)
        edge_ids.reverse()
        return [self.id_to_edge[edge_id] for edge_id in edge_ids]

    def _shortest_edge(self, u: Any, v: Any) -> Edge | None:
        data = self.graph.get_edge_data(u, v)
        if not data:
            return None
        key = min(data, key=lambda candidate: float(data[candidate].get("length", math.inf)))
        return (u, v, key)

    def expand_with_timestamps(
        self, matched_edges: Sequence[Edge], timestamps: Sequence[pd.Timestamp]
    ) -> tuple[list[Edge], list[pd.Timestamp]]:
        """Insert road connectors and interpolate a timestamp for every segment."""
        if len(matched_edges) != len(timestamps):
            raise ValueError("matched_edges and timestamps must have equal length")
        if not matched_edges:
            return [], []
        expanded_edges = [matched_edges[0]]
        expanded_times = [pd.Timestamp(timestamps[0])]
        for current_edge, current_time_raw in zip(matched_edges[1:], timestamps[1:]):
            current_time = pd.Timestamp(current_time_raw)
            previous_edge = expanded_edges[-1]
            previous_time = expanded_times[-1]
            if current_edge == previous_edge:
                continue
            _, previous_v, _ = previous_edge
            current_u, _, _ = current_edge
            additions: list[Edge] = []
            if previous_v != current_u:
                try:
                    nodes = nx.shortest_path(self.graph, previous_v, current_u, weight="length")
                except (nx.NetworkXNoPath, nx.NodeNotFound):
                    continue
                for u, v in zip(nodes[:-1], nodes[1:]):
                    edge = self._shortest_edge(u, v)
                    if edge is not None and edge != previous_edge and (not additions or additions[-1] != edge):
                        additions.append(edge)
            if not additions or additions[-1] != current_edge:
                additions.append(current_edge)
            delta = current_time - previous_time
            for index, edge in enumerate(additions, start=1):
                if edge == expanded_edges[-1]:
                    continue
                expanded_edges.append(edge)
                expanded_times.append(previous_time + delta * (index / len(additions)))
        return expanded_edges, expanded_times
