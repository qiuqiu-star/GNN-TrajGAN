from __future__ import annotations

import math
from typing import Iterable, Sequence


def haversine_km(lon1: float, lat1: float, lon2: float, lat2: float) -> float:
    radius_km = 6371.0088
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2) ** 2
    return 2 * radius_km * math.asin(math.sqrt(a))


def path_length_km(points: Sequence[Sequence[float]]) -> float:
    total = 0.0
    for p1, p2 in zip(points[:-1], points[1:]):
        total += haversine_km(float(p1[0]), float(p1[1]), float(p2[0]), float(p2[1]))
    return total
