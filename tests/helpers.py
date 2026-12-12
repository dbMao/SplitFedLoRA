from copy import deepcopy

import torch

from data.bundle import (
    ClientDataBundle,
    FederatedDataBundle,
)

from data.dataset import SequenceClassificationDataset


def make_toy_config():
    """
    构造一个不依赖真实数据的完整配置。

    配置字段与 CIFAR 配置保持一致的形状，
    测试不会触发下载。
    """

    return deepcopy({
        "experiment": {
            "name": "toy_test",
            "seed": 42,
            "seeds": [42],
        },
        "runtime": {
            "device": "cpu",
            "threads": 1,
            "allow_fallback": False,
            "mixed_precision": False,
            "precision": "fp16",
            "stop": {
                "after_round": 2,
                "after_phase": "post_aggregation",
            },
        },
        "data": {
            "dataset": "cifar10",
            "root": "unused",
            "num_clients": 3,
            "num_classes": 10,
            "patch_size": 4,
            "input_dim": 48,
            "sequence_length": 64,
            "train_samples_per_client": 8,
            "probe_samples_per_client": 4,
            "heterogeneity": 0.5,
            "heterogeneity_levels": [0.0, 0.5, 1.0],
            "dirichlet_alpha_min": 0.1,
            "dirichlet_alpha_max": 100.0,
            "augment": False,
        },
        "model": {
            "hidden_dim": 64,
            "num_heads": 4,
            "num_layers": 2,
            "ffn_hidden_dim": 256,
            "split_layer": 1,
            "dropout": 0.0,
            "use_positional_embedding": True,
        },
        "lora": {
            "rank": 4,
            "alpha": 8,
            "dropout": 0.0,
        },
        "training": {
            "rounds": 2,
            "local_epochs": 1,
            "batch_size": 8,
            "max_batches_per_client": 1,
            "optimizer": "sgd",
            "learning_rate": 0.01,
            "weight_decay": 0.0,
            "betas": [0.9, 0.999],
            "gradient_clip_norm": 1.0,
            "patience": None,
            "min_delta": 0.0,
            "min_rounds": 1,
        },
        "aggregation": {
            "method": "fedavg",
            "interval": 1,
        },
        "diagnostics": {
            "enabled": True,
            "representation": True,
            "gradient": True,
            "optimizer_state": True,
            "adaptation": True,
            "every_n_rounds": 1,
            "probe_batch_size": 4,
            "max_probe_samples_per_client": 4,
            "save_raw": False,
        },
        "output": {
            "root": "outputs",
            "save_checkpoints": True,
            "checkpoint_every_rounds": 1,
        },
    })


def make_toy_bundle(config=None):

    if config is None:
        config = make_toy_config()

    data_cfg = config["data"]

    num_clients = data_cfg["num_clients"]

    sequence_length = data_cfg["sequence_length"]
    input_dim = data_cfg["input_dim"]
    num_classes = data_cfg["num_classes"]

    generator = torch.Generator()
    generator.manual_seed(0)

    clients = []

    for client_id in range(num_clients):

        train_features = torch.randn(
            data_cfg["train_samples_per_client"],
            sequence_length,
            input_dim,
            generator=generator,
        )

        train_labels = (
            torch.arange(
                data_cfg["train_samples_per_client"]
            )
            % num_classes
        )

        probe_features = torch.randn(
            data_cfg["probe_samples_per_client"],
            sequence_length,
            input_dim,
            generator=generator,
        )

        probe_labels = (
            torch.arange(
                data_cfg["probe_samples_per_client"]
            )
            % num_classes
        )

        clients.append(
            ClientDataBundle(
                client_id=client_id,
                train_dataset=SequenceClassificationDataset(
                    train_features,
                    train_labels,
                ),
                probe_dataset=SequenceClassificationDataset(
                    probe_features,
                    probe_labels,
                ),
            )
        )

    test_features = torch.randn(
        16,
        sequence_length,
        input_dim,
        generator=generator,
    )

    test_labels = torch.arange(16) % num_classes

    test_dataset = SequenceClassificationDataset(
        test_features,
        test_labels,
    )

    return FederatedDataBundle(
        clients=clients,
        test_dataset=test_dataset,
        dataset_name="toy",
    )
