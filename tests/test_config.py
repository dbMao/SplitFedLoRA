from pathlib import Path
from copy import deepcopy

import pytest

from utils.config import (
    load_config,
    validate_config,
    ConfigError
)


ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    "filename",
    [
        "cpu_debug.yaml",
        "gpu_train.yaml"
    ]
)
def test_config_loading(filename):

    config_path = (
        ROOT / "configs" / filename
    )

    config = load_config(config_path)

    assert isinstance(config, dict)

    assert "experiment" in config
    assert "model" in config
    assert "training" in config

    print(
        f"\nSuccessfully loaded: {filename}"
    )


def test_cpu_debug_config():

    config = load_config(
        ROOT / "configs" / "cpu_debug.yaml"
    )

    assert config["runtime"]["device"] == "cpu"

    assert config["model"]["hidden_dim"] == 16

    assert config["training"]["optimizer"] == "sgd"

    assert config["aggregation"]["interval"] == 1

    assert config["runtime"]["stop"]["after_round"] == 3


def test_gpu_config():

    config = load_config(
        ROOT / "configs" / "gpu_train.yaml"
    )

    assert config["runtime"]["device"] == "cuda"

    assert config["runtime"]["mixed_precision"] is True

    assert config["model"]["hidden_dim"] == 256


def test_invalid_model_config():

    config = load_config(
        ROOT / "configs" / "cpu_debug.yaml"
    )

    config = deepcopy(config)

    # Hidden Dimension 不能被 Heads 整除
    config["model"]["num_heads"] = 3

    with pytest.raises(ConfigError):

        validate_config(config)


def test_invalid_aggregation_stop():

    config = load_config(
        ROOT / "configs" / "cpu_debug.yaml"
    )

    config = deepcopy(config)

    # 第2轮不会发生聚合（间隔为 3）
    config["aggregation"]["interval"] = 3
    config["runtime"]["stop"]["after_round"] = 2

    with pytest.raises(ConfigError):

        validate_config(config)