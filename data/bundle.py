from dataclasses import dataclass

from torch.utils.data import Dataset


@dataclass
class ClientDataBundle:
    """
    单个客户端的数据集合。

    train_dataset:
        用于正常训练。

    probe_dataset:
        用于固定机制诊断，不参与训练。
    """

    client_id: int

    train_dataset: Dataset

    probe_dataset: Dataset


@dataclass
class FederatedDataBundle:
    """
    整个联邦实验的数据集合。

    test_dataset:
        所有客户端共享的全局测试集。
    """

    clients: list[ClientDataBundle]

    test_dataset: Dataset | None = None

    dataset_name: str = "unknown"
