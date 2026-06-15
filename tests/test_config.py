from copy import deepcopy

import pytest

from gnn_trajgan.utils.config import ConfigurationError, load_config, validate_config


def test_all_repository_configs_are_valid():
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    for path in (root / "configs").glob("*.yaml"):
        assert load_config(path)["dataset"]["name"]


def test_invalid_privacy_mode_is_rejected():
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    cfg = load_config(root / "configs" / "demo.yaml")
    cfg = deepcopy(cfg)
    cfg["training"]["privacy"]["mode"] = "unknown"
    with pytest.raises(ConfigurationError):
        validate_config(cfg)
