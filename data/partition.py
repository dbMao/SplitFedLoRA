import torch

from data.bundle import (
    ClientDataBundle,
    FederatedDataBundle,
)

from data.dataset import SequenceClassificationDataset


def build_federated_datasets(config):
    """
    根据配置构建整个联邦数据集。

    data.dataset 支持：

        cifar10
        cifar100
        synthetic（临时保留，供测试使用）
    """

    data_cfg = config["data"]

    dataset_name = data_cfg.get(
        "dataset",
        "synthetic",
    )

    if dataset_name in ("cifar10", "cifar100"):

        from data.cifar import (
            build_cifar_federated_datasets,
        )

        return build_cifar_federated_datasets(config)

    if dataset_name == "synthetic":

        return _build_synthetic_datasets(config)

    raise ValueError(
        f"Unsupported dataset: {dataset_name}"
    )


def _build_synthetic_datasets(config):
    """
    合成数据后端（临时保留，供单元测试使用）。
    """

    from data.synthetic import (
        generate_class_prototypes,
        generate_client_shifts,
        generate_synthetic_samples,
    )

    data_cfg = config["data"]

    seed = config["experiment"]["seed"]

    num_clients = data_cfg["num_clients"]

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

    prototype_generator = torch.Generator()

    prototype_generator.manual_seed(seed)

    class_prototypes = generate_class_prototypes(
        num_classes=num_classes,
        input_dim=input_dim,
        generator=prototype_generator,
    )

    shift_generator = torch.Generator()

    shift_generator.manual_seed(seed + 1)

    client_shifts = generate_client_shifts(
        num_clients=num_clients,
        input_dim=input_dim,
        heterogeneity=heterogeneity,
        shift_scale=shift_scale,
        generator=shift_generator,
    )

    clients = []

    for client_id in range(num_clients):

        client_shift = client_shifts[client_id]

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
            generator=train_generator,
        )

        train_dataset = SequenceClassificationDataset(
            train_x,
            train_y,
        )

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
            generator=probe_generator,
        )

        probe_dataset = SequenceClassificationDataset(
            probe_x,
            probe_y,
        )

        clients.append(
            ClientDataBundle(
                client_id=client_id,
                train_dataset=train_dataset,
                probe_dataset=probe_dataset,
            )
        )

    return FederatedDataBundle(
        clients=clients,
        test_dataset=None,
        dataset_name="synthetic",
        class_prototypes=class_prototypes,
        client_shifts=client_shifts,
    )
