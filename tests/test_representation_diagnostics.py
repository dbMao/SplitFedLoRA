from pathlib import Path

import torch

from torch.utils.data import DataLoader, TensorDataset

from utils.config import load_config
from models.factory import build_federated_models

from diagnostics.representation import (
    probe_client_representations,
)


def clone_parameters(model):

    return [
        p.detach().clone()
        for p in model.parameters()
    ]


def test_representation_probe():

    torch.manual_seed(123)

    # =====================================
    # 1. 加载配置
    # =====================================

    project_root = Path(__file__).resolve().parents[1]

    config = load_config(
        project_root / "configs" / "cpu_train.yaml"
    )

    config["data"]["num_clients"] = 2

    input_dim = config["data"]["input_dim"]
    sequence_length = config["data"]["sequence_length"]
    hidden_dim = config["model"]["hidden_dim"]

    # =====================================
    # 2. 创建客户端
    # =====================================

    clients, server = build_federated_models(config)

    # =====================================
    # 3. 创建不同分布的 Probe Dataset
    # =====================================

    probe_loaders = []

    sample_counts = [8, 12]

    for client_id, count in enumerate(sample_counts):

        x = torch.randn(
            count,
            sequence_length,
            input_dim,
        )

        # 给不同客户端加入不同特征偏移
        x = x + client_id * 1.0

        labels = torch.arange(count) % config["data"]["num_classes"]

        dataset = TensorDataset(x, labels)

        loader = DataLoader(
            dataset,
            batch_size=4,
            shuffle=False,
        )

        probe_loaders.append(loader)

    # =====================================
    # 4. 保存模型参数及状态
    # =====================================

    clients_before = [
        clone_parameters(client)
        for client in clients
    ]

    client_modes = [
        client.training
        for client in clients
    ]

    # =====================================
    # 5. 执行表示分布探测
    # =====================================

    result = probe_client_representations(
        clients=clients,
        probe_loaders=probe_loaders,
        device="cpu",
    )

    # =====================================
    # 6. 检查基础统计量形状
    # =====================================

    assert result["means"].shape == (
        2,
        hidden_dim,
    )

    assert result["variances"].shape == (
        2,
        hidden_dim,
    )

    assert result["covariances"].shape == (
        2,
        hidden_dim,
        hidden_dim,
    )

    # =====================================
    # 7. 检查客户端间距离矩阵
    # =====================================

    assert result["mean_l2_distance"].shape == (2, 2)

    assert result["covariance_frobenius_distance"].shape == (
        2,
        2,
    )

    assert result["normalized_mean_distance"].shape == (
        2,
        2,
    )

    # =====================================
    # 8. 检查有效性
    # =====================================

    for key in (
        "means",
        "variances",
        "covariances",
        "mean_l2_distance",
        "covariance_frobenius_distance",
        "normalized_mean_distance",
        "mean_norm",
        "total_variance",
    ):

        assert torch.isfinite(
            result[key]
        ).all()

    # 方差不能为负
    assert torch.all(
        result["variances"] >= 0
    )

    # 协方差矩阵应该对称
    assert torch.allclose(
        result["covariances"],
        result["covariances"].transpose(-1, -2),
        atol=1e-8,
    )

    # =====================================
    # 9. 检查距离矩阵对称性
    # =====================================

    assert torch.allclose(
        result["mean_l2_distance"],
        result["mean_l2_distance"].T,
        atol=1e-8,
    )

    assert torch.allclose(
        result["covariance_frobenius_distance"],
        result["covariance_frobenius_distance"].T,
        atol=1e-8,
    )

    # 同一客户端与自己的距离为0
    assert torch.allclose(
    torch.diag(result["mean_l2_distance"]),
    torch.zeros_like(
        torch.diag(result["mean_l2_distance"])
    ),
    atol=1e-8,
)

    # =====================================
    # 10. 检查统计样本数量
    # =====================================

    assert result["num_examples"] == [8, 12]

    assert result["num_tokens"] == [
        8 * sequence_length,
        12 * sequence_length,
    ]

    # =====================================
    # 11. 检查模型没有被修改
    # =====================================

    for client, old_parameters in zip(
        clients,
        clients_before,
    ):

        for parameter, old_value in zip(
            client.parameters(),
            old_parameters,
        ):

            assert torch.equal(
                parameter.detach(),
                old_value,
            )

    # =====================================
    # 12. 检查训练模式恢复
    # =====================================

    assert [
        client.training
        for client in clients
    ] == client_modes


def test_representation_probe_rejects_empty_probe():

    project_root = Path(__file__).resolve().parents[1]

    config = load_config(
        project_root / "configs" / "cpu_train.yaml"
    )

    clients, server = build_federated_models(config)

    try:

        probe_client_representations(
            clients=clients,
            probe_loaders=[],
        )

    except ValueError:

        pass

    else:

        raise AssertionError(
            "Expected ValueError for mismatched probe loaders."
        )