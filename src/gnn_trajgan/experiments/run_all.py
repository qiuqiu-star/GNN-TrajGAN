from __future__ import annotations

import argparse
import json

from gnn_trajgan.evaluation.evaluate import evaluate
from gnn_trajgan.models.model import GNNTrajGAN
from gnn_trajgan.training.train import train
from gnn_trajgan.utils.config import load_config, project_root
from gnn_trajgan.utils.serialization import json_safe


def run(config_paths, epsilons, variants, repeats=False, protocol=None):
    summary = []
    for config_path in config_paths:
        cfg = load_config(config_path)
        seeds = cfg["training"].get("repeats", [cfg["training"]["seed"]]) if repeats else [cfg["training"]["seed"]]
        for epsilon in epsilons:
            for variant in variants:
                for seed in seeds:
                    checkpoint = train(config_path, variant=variant, epsilon=epsilon, seed=int(seed))
                    summary.append(evaluate(checkpoint, protocol=protocol))
    output = project_root() / "outputs" / "results" / "all_experiments.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(json_safe(summary), indent=2, allow_nan=False), encoding="utf-8")
    print(f"Saved experiment summary: {output}")
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--configs", nargs="+", required=True)
    parser.add_argument("--epsilons", nargs="+", type=float, default=[0.5, 1.0])
    parser.add_argument(
        "--variants",
        nargs="+",
        choices=sorted(GNNTrajGAN.VALID_VARIANTS),
        default=sorted(GNNTrajGAN.VALID_VARIANTS),
    )
    parser.add_argument("--repeats", action="store_true")
    parser.add_argument("--protocol", choices=["paired_conditioned", "independent"])
    args = parser.parse_args()
    run(args.configs, args.epsilons, args.variants, args.repeats, args.protocol)


if __name__ == "__main__":
    main()
