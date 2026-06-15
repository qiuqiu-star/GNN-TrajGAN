from __future__ import annotations

import argparse
import zipfile
from pathlib import Path
from typing import Iterator

import pandas as pd
from tqdm import tqdm

from gnn_trajgan.utils.config import load_config, resolve_path
from gnn_trajgan.utils.geo import haversine_km

STANDARD_COLUMNS = [
    "dataset", "traj_id", "source_traj_id", "user_id", "point_idx", "timestamp", "lon", "lat"
]


def _valid_point(lon: float, lat: float, bbox=None) -> bool:
    valid = -180 <= lon <= 180 and -90 <= lat <= 90 and not (lon == 0 and lat == 0)
    if valid and bbox:
        north, south, east, west = map(float, bbox)
        valid = west <= lon <= east and south <= lat <= north
    return valid


def _clean_points(points: list[dict], max_speed_kmh: float, time_gap_minutes: float, min_points: int, max_points: int) -> list[list[dict]]:
    if len(points) < min_points:
        return []
    points = sorted(points, key=lambda item: item["timestamp"])
    segments: list[list[dict]] = []
    current = [points[0]]
    for previous, current_point in zip(points[:-1], points[1:]):
        minutes = (current_point["timestamp"] - previous["timestamp"]).total_seconds() / 60.0
        if minutes <= 0:
            continue
        distance = haversine_km(previous["lon"], previous["lat"], current_point["lon"], current_point["lat"])
        speed = distance / (minutes / 60.0)
        if minutes > time_gap_minutes or speed > max_speed_kmh:
            if min_points <= len(current) <= max_points:
                segments.append(current)
            current = [current_point]
        else:
            current.append(current_point)
    if min_points <= len(current) <= max_points:
        segments.append(current)
    return segments


def _iter_tdrive(raw_dir: Path, bbox=None) -> Iterator[tuple[str, str, list[dict]]]:
    files = sorted(raw_dir.rglob("*.txt"))
    if not files:
        raise FileNotFoundError(f"No T-Drive txt files found under {raw_dir}")
    for file in tqdm(files, desc="Reading T-Drive"):
        points: list[dict] = []
        taxi_id = file.stem
        with file.open("r", encoding="utf-8", errors="ignore") as handle:
            for line in handle:
                parts = line.strip().split(",")
                if len(parts) < 4:
                    continue
                try:
                    taxi_id = str(parts[0])
                    timestamp = pd.to_datetime(parts[1])
                    longitude, latitude = float(parts[2]), float(parts[3])
                except Exception:
                    continue
                if _valid_point(longitude, latitude, bbox):
                    points.append({"timestamp": timestamp, "lon": longitude, "lat": latitude})
        if points:
            yield file.stem, taxi_id, points


def _iter_geolife(raw_dir: Path, bbox=None) -> Iterator[tuple[str, str, list[dict]]]:
    files = sorted(raw_dir.rglob("*.plt"))
    if not files:
        raise FileNotFoundError(f"No GeoLife .plt files found under {raw_dir}")
    for file in tqdm(files, desc="Reading GeoLife"):
        points: list[dict] = []
        user_id = file.parents[1].name if len(file.parents) > 1 else "unknown"
        with file.open("r", encoding="utf-8", errors="ignore") as handle:
            for _ in range(6):
                next(handle, None)
            for line in handle:
                parts = line.strip().split(",")
                if len(parts) < 7:
                    continue
                try:
                    latitude, longitude = float(parts[0]), float(parts[1])
                    timestamp = pd.to_datetime(f"{parts[5]} {parts[6]}")
                except Exception:
                    continue
                if _valid_point(longitude, latitude, bbox):
                    points.append({"timestamp": timestamp, "lon": longitude, "lat": latitude})
        if points:
            yield f"{user_id}_{file.stem}", user_id, points


def _find_porto_csv(raw_dir: Path) -> Path:
    direct = list(raw_dir.rglob("train.csv"))
    if direct:
        return direct[0]
    archives = list(raw_dir.rglob("train.csv.zip"))
    if not archives:
        raise FileNotFoundError(f"No train.csv or train.csv.zip found under {raw_dir}")
    archive = archives[0]
    target = archive.with_suffix("")
    if not target.exists():
        with zipfile.ZipFile(archive) as zipped:
            member = next((name for name in zipped.namelist() if name.endswith("train.csv")), None)
            if member is None:
                raise FileNotFoundError("train.csv not found inside Porto archive")
            with zipped.open(member) as source, target.open("wb") as destination:
                destination.write(source.read())
    return target


def _iter_porto(raw_dir: Path, bbox=None, max_trajectories: int | None = None) -> Iterator[tuple[str, str, list[dict]]]:
    csv_path = _find_porto_csv(raw_dir)
    count = 0
    for chunk in pd.read_csv(csv_path, chunksize=10000):
        for row in chunk.itertuples(index=False):
            if max_trajectories is not None and count >= max_trajectories:
                return
            try:
                if bool(getattr(row, "MISSING_DATA")):
                    continue
                coordinates = json.loads(getattr(row, "POLYLINE"))
                start = pd.to_datetime(int(getattr(row, "TIMESTAMP")), unit="s")
                taxi_id = str(getattr(row, "TAXI_ID"))
                trip_id = str(getattr(row, "TRIP_ID"))
            except Exception:
                continue
            points: list[dict] = []
            for index, pair in enumerate(coordinates):
                if not isinstance(pair, list) or len(pair) != 2:
                    continue
                longitude, latitude = float(pair[0]), float(pair[1])
                if _valid_point(longitude, latitude, bbox):
                    points.append({"timestamp": start + pd.Timedelta(seconds=15 * index), "lon": longitude, "lat": latitude})
            if points:
                count += 1
                yield trip_id, taxi_id, points


def preprocess(config_path: str | Path) -> Path:
    cfg = load_config(config_path)
    dataset = cfg["dataset"]
    name = dataset["name"].lower()
    raw_dir = resolve_path(dataset["raw_dir"])
    output = resolve_path(dataset["cleaned_points"])
    output.parent.mkdir(parents=True, exist_ok=True)
    bbox = dataset.get("bbox")
    max_trajectories = dataset.get("max_trajectories")
    if name == "tdrive":
        iterator = _iter_tdrive(raw_dir, bbox)
    elif name == "geolife":
        iterator = _iter_geolife(raw_dir, bbox)
    elif name == "porto":
        iterator = _iter_porto(raw_dir, bbox, max_trajectories)
    else:
        raise ValueError(f"Unsupported dataset: {name}")

    records: list[dict] = []
    new_trajectory_id = 0
    source_count = 0
    for source_id, user_id, points in iterator:
        source_count += 1
        for segment in _clean_points(
            points,
            float(dataset["max_speed_kmh"]),
            float(dataset["time_gap_minutes"]),
            int(dataset["min_points"]),
            int(dataset["max_points"]),
        ):
            for point_index, point in enumerate(segment):
                records.append(
                    {
                        "dataset": name,
                        "traj_id": new_trajectory_id,
                        "source_traj_id": source_id,
                        "user_id": user_id,
                        "point_idx": point_index,
                        "timestamp": point["timestamp"],
                        "lon": point["lon"],
                        "lat": point["lat"],
                    }
                )
            new_trajectory_id += 1
            if max_trajectories is not None and new_trajectory_id >= int(max_trajectories):
                break
        if max_trajectories is not None and new_trajectory_id >= int(max_trajectories):
            break

    frame = pd.DataFrame.from_records(records, columns=STANDARD_COLUMNS)
    if frame.empty:
        raise RuntimeError("Preprocessing produced no valid trajectories; check paths and thresholds")
    frame.to_csv(output, index=False)
    trajectory_count = int(frame["traj_id"].nunique())
    print(f"Saved {trajectory_count} trajectories / {len(frame)} points to {output}")
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    preprocess(args.config)


if __name__ == "__main__":
    main()
