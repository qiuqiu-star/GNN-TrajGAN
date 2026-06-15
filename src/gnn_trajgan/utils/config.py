from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml


class ConfigurationError(ValueError):
    """Raised when a configuration file is incomplete or inconsistent."""


def project_root() -> Path:
    return Path(__file__).resolve().parents[3]


def resolve_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else project_root() / path


def _require(mapping: dict[str, Any], keys: list[str], section: str) -> None:
    missing = [key for key in keys if key not in mapping]
    if missing:
        raise ConfigurationError(f"Missing keys in '{section}': {', '.join(missing)}")


def validate_config(cfg: dict[str, Any]) -> dict[str, Any]:
    _require(cfg, ["dataset", "model", "training", "map_matching", "evaluation"], "root")
    _require(cfg["dataset"], ["name", "raw_dir", "cleaned_points", "processed_file", "graph_file"], "dataset")
    _require(
        cfg["model"],
        [
            "seq_len", "node_feat_dim", "gat_hidden_dim", "road_emb_dim", "gat_heads",
            "seg_emb_dim", "time_emb_dim", "day_emb_dim", "lstm_hidden_dim",
            "gen_lstm_layers", "dis_lstm_layers", "max_candidates",
        ],
        "model",
    )
    _require(
        cfg["training"],
        ["train_ratio", "batch_size", "epochs", "lr_generator", "lr_discriminator", "feature_matching_weight", "seed"],
        "training",
    )
    _require(cfg["map_matching"], ["candidate_k", "search_radius_m", "sigma_z", "beta", "max_route_distance_m"], "map_matching")
    _require(cfg["evaluation"], ["protocol", "histogram_bins"], "evaluation")

    if int(cfg["model"]["seq_len"]) < 2:
        raise ConfigurationError("model.seq_len must be at least 2")
    if int(cfg["model"]["max_candidates"]) < 1:
        raise ConfigurationError("model.max_candidates must be positive")
    ratio = float(cfg["training"]["train_ratio"])
    if not 0.0 < ratio < 1.0:
        raise ConfigurationError("training.train_ratio must lie in (0, 1)")
    if int(cfg["training"]["epochs"]) < 1 or int(cfg["training"]["batch_size"]) < 1:
        raise ConfigurationError("training.epochs and training.batch_size must be positive")

    privacy = cfg["training"].setdefault("privacy", {})
    mode = str(privacy.setdefault("mode", "paper_dp"))
    if mode not in {"disabled", "paper_dp", "strict_dp"}:
        raise ConfigurationError("training.privacy.mode must be disabled, paper_dp, or strict_dp")
    privacy.setdefault("target_epsilon", 1.0)
    privacy.setdefault("target_delta", "auto")
    privacy.setdefault("max_grad_norm", 1.0)
    privacy.setdefault("secure_mode", False)
    privacy.setdefault("poisson_sampling", True)
    privacy.setdefault("strict_prior_budget_fraction", 0.05)
    privacy.setdefault("strict_feature_budget_fraction", 0.15)
    privacy.setdefault("strict_feature_clip_norm", 1.0)
    if mode != "disabled" and float(privacy["target_epsilon"]) <= 0:
        raise ConfigurationError("training.privacy.target_epsilon must be positive")
    if mode == "strict_dp":
        p = float(privacy["strict_prior_budget_fraction"])
        f = float(privacy["strict_feature_budget_fraction"])
        if p <= 0 or f <= 0 or p + f >= 0.5:
            raise ConfigurationError("strict privacy fractions must be positive and sum to less than 0.5")

    protocol = str(cfg["evaluation"]["protocol"])
    if protocol not in {"paired_conditioned", "independent"}:
        raise ConfigurationError("evaluation.protocol must be paired_conditioned or independent")
    return cfg


def load_config(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    with path.open("r", encoding="utf-8") as handle:
        loaded = yaml.safe_load(handle)
    if not isinstance(loaded, dict):
        raise ConfigurationError(f"Configuration root must be a mapping: {path}")
    cfg = validate_config(deepcopy(loaded))
    cfg["_config_path"] = str(path.resolve())
    return cfg
