from pathlib import Path
from copy import deepcopy

import pytest

from utils.config import (
    load_config,
    validate_config,
    ConfigError
)

from tests.helpers import make_toy_config


ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    "filename",
    [
        "cifar10_cpu.yaml",
        "cifar10_gpu.yaml",
        "cifar100_gpu.yaml",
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


def test_cifar10_cpu_config():

    config = load_config(
        ROOT / "configs" / "cifar10_cpu.yaml"
    )

    assert config["runtime"]["device"] == "cpu"
    assert config["runtime"]["threads"] == 4

    assert config["data"]["dataset"] == "cifar10"
    assert config["data"]["num_clients"] == 3
    assert config["data"]["patch_size"] == 8
    assert config["data"]["input_dim"] == 192
    assert config["data"]["sequence_length"] == 16
    assert config["data"]["num_classes"] == 10

    assert config["model"]["hidden_dim"] == 256
    assert config["model"]["ffn_hidden_dim"] == 1024
    assert config["model"]["num_heads"] == 4
    assert config["model"]["num_layers"] == 6
    assert config["model"]["split_layer"] == 3

    assert config["lora"]["rank"] == 8
    assert config["lora"]["alpha"] == 8

    assert config["training"]["optimizer"] == "sgd"
    assert config["training"]["rounds"] == 5
    assert config["training"]["batch_size"] == 32
    assert config["training"]["max_batches_per_client"] == 4

    assert config["experiment"]["seeds"] == [42, 666, 789]

    assert config["diagnostics"]["probe_batch_size"] == 32
    assert config["diagnostics"]["save_raw"] is False

    assert config["output"]["root"] == "outputs"

    assert config["aggregation"]["interval"] == 1

    assert config["runtime"]["stop"]["after_round"] == 5


def test_toy_config_is_valid():

    validate_config(make_toy_config())


def test_cifar10_gpu_config():

    config = load_config(
        ROOT / "configs" / "cifar10_gpu.yaml"
    )

    assert config["runtime"]["device"] == "cuda"

    assert config["runtime"]["mixed_precision"] is True

    assert config["model"]["hidden_dim"] == 256

    assert config["data"]["dataset"] == "cifar10"
    assert config["data"]["num_classes"] == 10
    assert config["data"]["patch_size"] == 4
    assert config["data"]["input_dim"] == 48
    assert config["data"]["sequence_length"] == 64


def test_cifar100_gpu_config():

    config = load_config(
        ROOT / "configs" / "cifar100_gpu.yaml"
    )

    assert config["data"]["dataset"] == "cifar100"
    assert config["data"]["num_classes"] == 100
    assert config["data"]["patch_size"] == 4
    assert config["data"]["input_dim"] == 48
    assert config["data"]["sequence_length"] == 64


def test_invalid_model_config():

    config = load_config(
        ROOT / "configs" / "cifar10_cpu.yaml"
    )

    config = deepcopy(config)

    # Hidden Dimension 不能被 Heads 整除
    config["model"]["num_heads"] = 3

    with pytest.raises(ConfigError):

        validate_config(config)


def test_invalid_aggregation_stop():

    config = load_config(
        ROOT / "configs" / "cifar10_cpu.yaml"
    )

    config = deepcopy(config)

    # 第2轮不会发生聚合（间隔为 3）
    config["aggregation"]["interval"] = 3
    config["runtime"]["stop"]["after_round"] = 2

    with pytest.raises(ConfigError):

        validate_config(config)