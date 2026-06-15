from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from gnn_trajgan.utils.serialization import json_safe

METRICS = [
    "hausdorff_km", "mutual_information", "jsd_segment_frequency",
    "jsd_trip_length", "jsd_trip_duration", "transition_valid_rate",
]


def aggregate(input_path: str | Path, output_path: str | Path):
    records = json.loads(Path(input_path).read_text(encoding="utf-8"))
    groups = defaultdict(list)
    for record in records:
        key = (
            record["dataset"], record["variant"], record["epsilon_target"],
            record.get("evaluation_protocol", "unknown"),
        )
        groups[key].append(record)
    summary = []
    for (dataset, variant, epsilon, protocol), rows in sorted(groups.items(), key=str):
        item = {
            "dataset": dataset, "variant": variant, "epsilon": epsilon,
            "evaluation_protocol": protocol, "repeats": len(rows),
        }
        for metric in METRICS:
            values = np.asarray([row[metric] for row in rows], dtype=float)
            item[f"{metric}_mean"] = float(np.mean(values))
            item[f"{metric}_std"] = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
        summary.append(item)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(json_safe(summary), indent=2, allow_nan=False), encoding="utf-8")
    csv_path = output.with_suffix(".csv")
    if summary:
        with csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(summary[0].keys()))
            writer.writeheader()
            writer.writerows(summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    aggregate(args.input, args.output)


if __name__ == "__main__":
    main()
