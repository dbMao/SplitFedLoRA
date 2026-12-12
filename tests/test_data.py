from pathlib import Path
from copy import deepcopy

import torch

from utils.config import load_config

from data.partition import build_federated_datasets

from data.dataset import create_dataloader


ROOT = Path(__file__).resolve().parents[1]


def get_test_config():

    return load_config(
        ROOT / "configs" / "cpu_train.yaml"
    )


def test_dataset_shapes():

    config = get_test_config()

    federated_data = build_federated_datasets(
        config
    )

    data_cfg = config["data"]

    assert (
        len(federated_data.clients)
        == data_cfg["num_clients"]
    )

    for client in federated_data.clients:

        train = client.train_dataset

        probe = client.probe_dataset

        assert (
            len(train)
            == data_cfg["train_samples_per_client"]
        )

        assert (
            len(probe)
            == data_cfg["probe_samples_per_client"]
        )

        x, y = train[0]

        assert x.shape == (
            data_cfg["sequence_length"],
            data_cfg["input_dim"],
        )

        assert y.ndim == 0

        assert x.dtype == torch.float32

        assert y.dtype == torch.long


def test_data_reproducibility():

    config = get_test_config()

    data1 = build_federated_datasets(
        config
    )

    data2 = build_federated_datasets(
        config
    )

    for client1, client2 in zip(
        data1.clients,
        data2.clients
    ):

        assert torch.equal(
            client1.train_dataset.features,
            client2.train_dataset.features
        )

        assert torch.equal(
            client1.probe_dataset.features,
            client2.probe_dataset.features
        )

        assert torch.equal(
            client1.train_dataset.labels,
            client2.train_dataset.labels
        )


def test_heterogeneity_control():

    config = get_test_config()

    config_zero = deepcopy(config)

    config_zero["data"]["heterogeneity"] = 0.0

    config_high = deepcopy(config)

    config_high["data"]["heterogeneity"] = 1.0

    data_zero = build_federated_datasets(
        config_zero
    )

    data_high = build_federated_datasets(
        config_high
    )

    # 异构程度为0，所有客户端偏移都为0
    assert torch.allclose(
        data_zero.client_shifts,
        torch.zeros_like(data_zero.client_shifts)
    )

    # 异构程度为1，客户端之间存在不同偏移
    assert not torch.allclose(
        data_high.client_shifts[0],
        data_high.client_shifts[1]
    )

    # 检查偏移向量的尺度
    shift_norms = torch.norm(
        data_high.client_shifts,
        dim=1
    )

    assert torch.allclose(
        shift_norms,
        torch.ones_like(shift_norms),
        atol=1e-5
    )


def test_probe_dataset_is_fixed_and_independent():

    config = get_test_config()

    data1 = build_federated_datasets(
        config
    )

    data2 = build_federated_datasets(
        config
    )

    for client1, client2 in zip(
        data1.clients,
        data2.clients
    ):

        # Probe 数据可以重复生成
        assert torch.equal(
            client1.probe_dataset.features,
            client2.probe_dataset.features
        )

        # Probe 与训练数据不是同一批样本
        assert not torch.equal(
            client1.probe_dataset.features,
            client1.train_dataset.features[:32]
        )


def test_dataloader():

    config = get_test_config()

    federated_data = build_federated_datasets(
        config
    )

    dataset = (
        federated_data.clients[0].train_dataset
    )

    loader = create_dataloader(
        dataset=dataset,
        batch_size=4,
        shuffle=False,
        seed=42
    )

    x, y = next(iter(loader))

    data_cfg = config["data"]

    assert x.shape == (
        4,
        data_cfg["sequence_length"],
        data_cfg["input_dim"],
    )

    assert y.shape == (4,)


def test_label_distribution():

    config = get_test_config()

    federated_data = build_federated_datasets(
        config
    )

    for client in federated_data.clients:

        labels = (
            client.train_dataset.labels
        )

        unique_labels = torch.unique(labels)

        assert len(unique_labels) == 3

        counts = torch.bincount(
            labels,
            minlength=3
        )

        # 每个类别的样本数量最多相差1
        assert counts.max() - counts.min() <= 1