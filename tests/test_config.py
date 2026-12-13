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
        "cpu_train.yaml",
        "gpu_train.yaml",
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


def test_cpu_config():

    config = load_config(
        ROOT / "configs" / "cpu_train.yaml"
    )

    assert config["runtime"]["device"] == "cpu"
    assert config["runtime"]["threads"] == 4

    assert config["data"]["dataset"] == "cifar10"
    assert config["data"]["num_clients"] == 3
    assert config["data"]["patch_size"] == 8
    assert config["data"]["input_dim"] == 192
    assert config["data"]["sequence_length"] == 16
    assert config["data"]["num_classes"] == 10
    assert config["data"]["train_samples_per_client"] == 1000
    assert config["data"]["probe_samples_per_client"] == 200
    assert config["data"]["test_samples"] == 2000

    assert config["model"]["hidden_dim"] == 256
    assert config["model"]["ffn_hidden_dim"] == 1024
    assert config["model"]["num_heads"] == 4
    assert config["model"]["num_layers"] == 6
    assert config["model"]["split_layer"] == 3

    assert config["lora"]["rank"] == 8
    assert config["lora"]["alpha"] == 8

    assert config["training"]["optimizer"] == "sgd"
    assert config["training"]["rounds"] == 100
    assert config["training"]["patience"] == 15
    assert config["training"]["min_delta"] == 0.001
    assert config["training"]["min_rounds"] == 30
    assert config["training"]["batch_size"] == 32
    assert config["training"]["max_batches_per_client"] == 4

    assert config["experiment"]["seeds"] == [42, 666, 789]

    assert config["diagnostics"]["probe_batch_size"] == 32
    assert config["diagnostics"]["save_raw"] is False

    assert config["output"]["root"] == "outputs"

    assert config["aggregation"]["interval"] == 1

    assert config["runtime"]["stop"]["after_round"] == 100


def test_toy_config_is_valid():

    validate_config(make_toy_config())


def test_gpu_config():

    config = load_config(
        ROOT / "configs" / "gpu_train.yaml"
    )

    assert config["runtime"]["device"] == "cuda"

    assert config["runtime"]["mixed_precision"] is True

    assert config["model"]["hidden_dim"] == 384
    assert config["model"]["num_layers"] == 8
    assert config["model"]["split_layer"] == 4

    assert config["data"]["dataset"] == "cifar10"
    assert config["data"]["num_clients"] == 10
    assert config["data"]["num_classes"] == 10
    assert config["data"]["patch_size"] == 4
    assert config["data"]["input_dim"] == 48
    assert config["data"]["sequence_length"] == 64
    assert config["training"]["rounds"] == 300
    assert config["training"]["patience"] == 20
    assert config["training"]["min_delta"] == 0.0005
    assert config["training"]["min_rounds"] == 50

    assert config["aggregation"]["interval"] == 1


def test_dataset_switch_to_cifar100():

    config = load_config(
        ROOT / "configs" / "gpu_train.yaml"
    )

    config = deepcopy(config)

    config["data"]["dataset"] = "cifar100"
    config["data"]["num_classes"] = 100

    validate_config(config)


def test_invalid_model_config():

    config = load_config(
        ROOT / "configs" / "cpu_train.yaml"
    )

    config = deepcopy(config)

    # Hidden Dimension 不能被 Heads 整除
    config["model"]["num_heads"] = 3

    with pytest.raises(ConfigError):

        validate_config(config)


def test_aggregation_stop_allows_non_multiple_interval():

    config = load_config(
        ROOT / "configs" / "cpu_train.yaml"
    )

    config = deepcopy(config)

    # 第2轮不会发生聚合（间隔为 3），但延迟聚合允许
    # 在非聚合轮的 round-end 停止。
    config["aggregation"]["interval"] = 3
    config["runtime"]["stop"]["after_round"] = 2

    validate_config(config)