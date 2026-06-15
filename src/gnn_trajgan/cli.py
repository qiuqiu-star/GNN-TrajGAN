from __future__ import annotations

import argparse


def main() -> None:
    parser = argparse.ArgumentParser(prog="gnn-trajgan")
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_parser = subparsers.add_parser("train")
    train_parser.add_argument("--config", required=True)
    train_parser.add_argument("--variant", default="full")
    train_parser.add_argument("--epsilon", type=float)
    train_parser.add_argument("--seed", type=int)

    evaluate_parser = subparsers.add_parser("evaluate")
    evaluate_parser.add_argument("--checkpoint", required=True)
    evaluate_parser.add_argument("--batch-size", type=int, default=64)
    evaluate_parser.add_argument("--protocol", choices=["paired_conditioned", "independent"])

    args = parser.parse_args()
    if args.command == "train":
        from gnn_trajgan.training.train import train

        train(args.config, args.variant, args.epsilon, args.seed)
    elif args.command == "evaluate":
        from gnn_trajgan.evaluation.evaluate import evaluate

        evaluate(args.checkpoint, args.batch_size, args.protocol)


if __name__ == "__main__":
    main()
