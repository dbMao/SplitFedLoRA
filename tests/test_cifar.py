import pickle

from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
import torch

from data.cifar import (
    CIFAR_MEAN,
    CIFAR_STD,
    CIFARSubsetDataset,
    build_cifar_federated_datasets,
    map_heterogeneity_level,
    load_cifar_arrays,
    partition_indices_by_dirichlet,
    patchify_images,
    split_train_probe,
)

from utils.config import (
    ConfigError,
    load_config,
    validate_config,
)


ROOT = Path(__file__).resolve().parents[1]


def test_patchify_shapes_and_values():

    images = torch.arange(
        2 * 3 * 32 * 32,
        dtype=torch.float32,
    ).reshape(2, 3, 32, 32)

    patches = patchify_images(images, patch_size=4)

    assert patches.shape == (2, 64, 48)

    expected = images[
        0, :, 0:4, 0:4
    ].reshape(-1)

    assert torch.equal(
        patches[0, 0],
        expected,
    )


def test_patchify_rejects_invalid_patch_size():

    images = torch.zeros(1, 3, 32, 32)

    with pytest.raises(ValueError):
        patchify_images(images, patch_size=5)


def test_dirichlet_partition_covers_all_samples():

    labels = np.repeat(
        np.arange(10),
        100,
    )

    partitions = partition_indices_by_dirichlet(
        labels=labels,
        num_clients=5,
        num_classes=10,
        alpha=0.1,
        rng=np.random.default_rng(0),
    )

    assert len(partitions) == 5

    concatenated = np.concatenate(partitions)

    assert len(concatenated) == len(labels)

    assert set(concatenated.tolist()) == set(
        range(len(labels))
    )

    assert all(len(part) >= 2 for part in partitions)

    # 强 Dirichlet 下不同客户端的标签分布应不同
    distributions = [
        np.bincount(labels[part], minlength=10)
        for part in partitions
    ]

    assert not all(
        np.array_equal(distributions[0], item)
        for item in distributions[1:]
    )


def test_dirichlet_partition_is_deterministic():

    labels = np.repeat(np.arange(10), 20)

    first = partition_indices_by_dirichlet(
        labels,
        num_clients=3,
        num_classes=10,
        alpha=0.5,
        rng=np.random.default_rng(123),
    )

    second = partition_indices_by_dirichlet(
        labels,
        num_clients=3,
        num_classes=10,
        alpha=0.5,
        rng=np.random.default_rng(123),
    )

    for left, right in zip(first, second):
        assert np.array_equal(left, right)


def test_split_train_probe_is_disjoint():

    indices = np.arange(100)

    train, probe = split_train_probe(
        indices,
        probe_size=20,
        train_size=40,
        rng=np.random.default_rng(0),
    )

    assert len(train) == 40
    assert len(probe) == 20

    assert set(train).isdisjoint(set(probe))


def test_map_heterogeneity_level():

    assert map_heterogeneity_level(
        0.0,
        0.1,
        100.0,
    ) == pytest.approx(100.0)

    assert map_heterogeneity_level(
        1.0,
        0.1,
        100.0,
    ) == pytest.approx(0.1)

    middle = map_heterogeneity_level(
        0.5,
        0.1,
        100.0,
    )

    assert 0.1 < middle < 100.0


def test_cifar_dataset_shapes():

    images = torch.randint(
        0,
        255,
        (32, 3, 32, 32),
        dtype=torch.uint8,
    )

    labels = torch.arange(32) % 10

    dataset = CIFARSubsetDataset(
        images=images,
        labels=labels,
        indices=np.arange(32),
        patch_size=4,
        mean=CIFAR_MEAN["cifar10"],
        std=CIFAR_STD["cifar10"],
        train=False,
    )

    features, label = dataset[0]

    assert features.shape == (64, 48)

    assert isinstance(label, int)


def test_build_cifar_bundle(monkeypatch):

    train_x = np.zeros(
        (200, 3, 32, 32),
        dtype=np.uint8,
    )

    train_y = np.arange(200) % 10

    test_x = np.zeros(
        (50, 3, 32, 32),
        dtype=np.uint8,
    )

    test_y = np.arange(50) % 10

    monkeypatch.setattr(
        "data.cifar.load_cifar_arrays",
        lambda root, dataset_name: (
            train_x,
            train_y,
            test_x,
            test_y,
        ),
    )

    config = {
        "experiment": {"seed": 0},
        "data": {
            "dataset": "cifar10",
            "root": "unused",
            "num_clients": 2,
            "num_classes": 10,
            "patch_size": 4,
            "input_dim": 48,
            "sequence_length": 64,
            "train_samples_per_client": 40,
            "probe_samples_per_client": 10,
            "test_samples": 20,
            "heterogeneity": 0.5,
            "dirichlet_alpha_min": 0.1,
            "dirichlet_alpha_max": 100.0,
            "augment": False,
        },
    }

    bundle = build_cifar_federated_datasets(config)

    assert bundle.dataset_name == "cifar10"

    assert len(bundle.clients) == 2

    assert len(bundle.test_dataset) == 20

    for client in bundle.clients:

        assert len(client.train_dataset) == 40
        assert len(client.probe_dataset) == 10

        train_indices = set(
            client.train_dataset.indices.tolist()
        )

        probe_indices = set(
            client.probe_dataset.indices.tolist()
        )

        assert train_indices.isdisjoint(probe_indices)


def test_load_cifar100_arrays(monkeypatch, tmp_path):

    directory = tmp_path / "cifar-100-python"
    directory.mkdir()

    train = {
        b"data": np.zeros(
            (4, 3072),
            dtype=np.uint8,
        ),
        b"fine_labels": [0, 1, 2, 3],
    }

    test = {
        b"data": np.ones(
            (2, 3072),
            dtype=np.uint8,
        ),
        b"fine_labels": [4, 5],
    }

    with (directory / "train").open("wb") as file:
        pickle.dump(train, file)

    with (directory / "test").open("wb") as file:
        pickle.dump(test, file)

    monkeypatch.setattr(
        "data.cifar.ensure_cifar",
        lambda root, dataset_name: directory,
    )

    train_x, train_y, test_x, test_y = load_cifar_arrays(
        tmp_path,
        "cifar100",
    )

    assert train_x.shape == (4, 3, 32, 32)
    assert test_x.shape == (2, 3, 32, 32)

    assert train_y.tolist() == [0, 1, 2, 3]
    assert test_y.tolist() == [4, 5]


def test_cifar_config_rejects_invalid_patch_size():

    config = load_config(
        ROOT / "configs" / "cpu_train.yaml"
    )

    config = deepcopy(config)

    config["data"]["patch_size"] = 5

    with pytest.raises(ConfigError):
        validate_config(config)


def test_cifar_config_rejects_wrong_class_count():

    config = load_config(
        ROOT / "configs" / "cpu_train.yaml"
    )

    config = deepcopy(config)

    config["data"]["num_classes"] = 100

    with pytest.raises(ConfigError):
        validate_config(config)
