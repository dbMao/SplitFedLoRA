from dataclasses import dataclass

import torch

from data.synthetic import (
    generate_class_prototypes,
    generate_client_shifts,
    generate_synthetic_samples
)

from data.dataset import SequenceClassificationDataset


@dataclass
class ClientDataBundle:
    """
    单个客户端的数据集合。

    train_dataset:
        用于正常训练。

    probe_dataset:
        用于固定机制诊断。
    """

    client_id: int

    train_dataset: SequenceClassificationDataset

    probe_dataset: SequenceClassificationDataset


@dataclass
class FederatedDataBundle:
    """
    整个联邦实验的数据集合。
    """

    clients: list[ClientDataBundle]

    class_prototypes: torch.Tensor

    client_shifts: torch.Tensor


def build_federated_datasets(
    config: dict
) -> FederatedDataBundle:
    """
    根据配置构建整个联邦数据集。
    """

    data_cfg = config["data"]

    seed = config["experiment"]["seed"]

    num_clients = data_cfg["num_clients"]

    # --------------------------------------
    # 1. 读取数据参数
    # --------------------------------------

    train_samples = (
        data_cfg["train_samples_per_client"]
    )

    probe_samples = (
        data_cfg["probe_samples_per_client"]
    )

    input_dim = data_cfg["input_dim"]

    sequence_length = data_cfg["sequence_length"]

    num_classes = data_cfg["num_classes"]

    heterogeneity = data_cfg["heterogeneity"]

    noise_std = data_cfg["noise_std"]

    shift_scale = data_cfg["shift_scale"]

    # --------------------------------------
    # 2. 创建共享随机种子
    # --------------------------------------

    prototype_generator = torch.Generator()

    prototype_generator.manual_seed(seed)

    # --------------------------------------
    # 3. 生成全局类别原型
    # --------------------------------------

    class_prototypes = generate_class_prototypes(
        num_classes=num_classes,
        input_dim=input_dim,
        generator=prototype_generator
    )

    # --------------------------------------
    # 4. 生成客户端特征偏移
    # --------------------------------------

    shift_generator = torch.Generator()

    shift_generator.manual_seed(seed + 1)

    client_shifts = generate_client_shifts(
        num_clients=num_clients,
        input_dim=input_dim,
        heterogeneity=heterogeneity,
        shift_scale=shift_scale,
        generator=shift_generator
    )

    # --------------------------------------
    # 5. 分别生成各客户端的数据
    # --------------------------------------

    clients = []

    for client_id in range(num_clients):

        # 获取当前客户端的偏移
        client_shift = client_shifts[
            client_id
        ]

        # ==================================
        # 生成训练集
        # ==================================

        train_generator = torch.Generator()

        train_generator.manual_seed(
            seed + 1000 + client_id
        )

        train_x, train_y = generate_synthetic_samples(
            num_samples=train_samples,
            sequence_length=sequence_length,
            input_dim=input_dim,
            num_classes=num_classes,
            class_prototypes=class_prototypes,
            client_shift=client_shift,
            noise_std=noise_std,
            generator=train_generator
        )

        train_dataset = SequenceClassificationDataset(
            train_x,
            train_y
        )

        # ==================================
        # 生成固定 Probe Dataset
        # ==================================

        probe_generator = torch.Generator()

        probe_generator.manual_seed(
            seed + 10000 + client_id
        )

        probe_x, probe_y = generate_synthetic_samples(
            num_samples=probe_samples,
            sequence_length=sequence_length,
            input_dim=input_dim,
            num_classes=num_classes,
            class_prototypes=class_prototypes,
            client_shift=client_shift,
            noise_std=noise_std,
            generator=probe_generator
        )

        probe_dataset = SequenceClassificationDataset(
            probe_x,
            probe_y
        )

        # ==================================
        # 封装客户端数据
        # ==================================

        client_bundle = ClientDataBundle(
            client_id=client_id,
            train_dataset=train_dataset,
            probe_dataset=probe_dataset
        )

        clients.append(client_bundle)

    # --------------------------------------
    # 6. 返回完整联邦数据集合
    # --------------------------------------

    return FederatedDataBundle(
        clients=clients,
        class_prototypes=class_prototypes,
        client_shifts=client_shifts
    )