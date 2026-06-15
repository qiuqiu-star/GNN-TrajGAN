from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

DISPLAY_NAMES = {
    "full": "GNN-TrajGAN",
    "without_gat": "w/o GAT",
    "without_attention": "w/o Attention",
    "DP-TrajGAN": "DP-TrajGAN",
    "RNC-DP": "RNC-DP",
    "LGAN-DP": "LGAN-DP",
}


def _load(path: str | Path) -> list[dict]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _value(row: dict, metric: str):
    return row.get(metric, row.get(f"{metric}_mean"))


def _epsilon(row: dict):
    return row.get("epsilon_target", row.get("epsilon"))


def _bar(records, metric, epsilon, variants, output, ylabel):
    datasets = sorted({row["dataset"] for row in records})
    x = np.arange(len(datasets))
    width = 0.8 / max(len(variants), 1)
    fig, axis = plt.subplots(figsize=(8, 4.8))
    for index, variant in enumerate(variants):
        values = []
        for dataset in datasets:
            row = next(
                (
                    item for item in records
                    if item["dataset"] == dataset
                    and item["variant"] == variant
                    and float(_epsilon(item)) == float(epsilon)
                ),
                None,
            )
            values.append(np.nan if row is None else _value(row, metric))
        axis.bar(x + (index - (len(variants) - 1) / 2) * width, values, width, label=DISPLAY_NAMES.get(variant, variant))
    axis.set_xticks(x, datasets)
    axis.set_ylabel(ylabel)
    axis.set_title(f"ε = {epsilon:g}")
    axis.legend()
    fig.tight_layout()
    fig.savefig(output, dpi=300)
    plt.close(fig)


def plot_article_figures(input_path: str | Path, output_dir: str | Path):
    records = _load(input_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    available = {row["variant"] for row in records}
    comparison = [name for name in ["LGAN-DP", "DP-TrajGAN", "RNC-DP", "full"] if name in available]
    ablations = [name for name in ["full", "without_gat", "without_attention"] if name in available]
    for epsilon in [0.5, 1.0]:
        if comparison:
            _bar(records, "hausdorff_km", epsilon, comparison, output_dir / f"fig2_hd_eps{epsilon:g}.png", "HD (km)")
            _bar(records, "mutual_information", epsilon, comparison, output_dir / f"fig3_mi_eps{epsilon:g}.png", "MI")
        if ablations:
            _bar(records, "hausdorff_km", epsilon, ablations, output_dir / f"fig4_ablation_hd_eps{epsilon:g}.png", "HD (km)")
            _bar(records, "mutual_information", epsilon, ablations, output_dir / f"fig6_ablation_mi_eps{epsilon:g}.png", "MI")

    metrics = ["jsd_segment_frequency", "jsd_trip_length", "jsd_trip_duration"]
    labels = ["p_seg(r)", "p_len(l)", "p_dur(t)"]
    for dataset in sorted({row["dataset"] for row in records}):
        rows = [row for row in records if row["dataset"] == dataset and float(_epsilon(row)) == 0.5]
        if not ablations:
            continue
        x = np.arange(3)
        width = 0.8 / len(ablations)
        fig, axis = plt.subplots(figsize=(6.5, 4.5))
        for index, variant in enumerate(ablations):
            row = next((item for item in rows if item["variant"] == variant), None)
            values = [np.nan] * 3 if row is None else [_value(row, metric) for metric in metrics]
            axis.bar(x + (index - (len(ablations) - 1) / 2) * width, values, width, label=DISPLAY_NAMES.get(variant, variant))
        axis.set_xticks(x, labels)
        axis.set_ylabel("JSD")
        axis.set_title(dataset)
        axis.legend()
        fig.tight_layout()
        fig.savefig(output_dir / f"fig5_ablation_jsd_{dataset}.png", dpi=300)
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output-dir", default="outputs/figures")
    args = parser.parse_args()
    plot_article_figures(args.input, args.output_dir)


if __name__ == "__main__":
    main()
