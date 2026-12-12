def build_federated_datasets(config):
    """
    根据配置构建整个联邦数据集。

    当前支持：

        cifar10
        cifar100
    """

    data_cfg = config["data"]

    dataset_name = data_cfg.get("dataset")

    if dataset_name in ("cifar10", "cifar100"):

        from data.cifar import (
            build_cifar_federated_datasets,
        )

        return build_cifar_federated_datasets(config)

    raise ValueError(
        f"Unsupported dataset: {dataset_name}"
    )
