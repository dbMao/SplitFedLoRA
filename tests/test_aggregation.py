import pytest
import torch

from models.factory import build_federated_models
from utils.config import load_config

from algorithms.aggregation import aggregate_client_models


def get_parameters(model, trainable_only=False):

    if trainable_only:
        return {
            name: parameter
            for name, parameter in model.named_parameters()
            if parameter.requires_grad
        }

    return dict(model.named_parameters())


def test_weighted_fedavg():

    torch.manual_seed(123)

    # =====================================
    # 1. 创建两个客户端
    # =====================================

    from pathlib import Path

    project_root = Path(__file__).resolve().parents[1]

    config = load_config(
        project_root / "configs" / "cpu_train.yaml"
    )

    # 此测试需要两个客户端
    config["data"]["num_clients"] = 2

    clients, server = build_federated_models(config)

    client1, client2 = clients

    params1 = get_parameters(
        client1,
        trainable_only=True,
    )

    params2 = get_parameters(
        client2,
        trainable_only=True,
    )

    # =====================================
    # 2. 人工构造不同客户端参数
    # =====================================

    with torch.no_grad():

        for parameter in params1.values():
            parameter.fill_(1.0)

        for parameter in params2.values():
            parameter.fill_(3.0)

    # =====================================
    # 3. 保存冻结参数
    # =====================================

    frozen_params = [
        p
        for client in clients
        for p in client.parameters()
        if not p.requires_grad
    ]

    frozen_before = [
        p.detach().clone()
        for p in frozen_params
    ]

    # =====================================
    # 4. 执行加权聚合
    # =====================================

    result = aggregate_client_models(
        clients=clients,
        sample_counts=[1, 3],
    )

    # 预期：
    # (1 * 1 + 3 * 3) / 4 = 2.5

    # =====================================
    # 5. 检查加权平均结果
    # =====================================

    params1_after = get_parameters(
        client1,
        trainable_only=True,
    )

    params2_after = get_parameters(
        client2,
        trainable_only=True,
    )

    for name in params1_after:

        assert torch.allclose(
            params1_after[name],
            torch.full_like(
                params1_after[name],
                2.5,
            ),
        )

        assert torch.equal(
            params1_after[name],
            params2_after[name],
        )

    # =====================================
    # 6. 检查冻结参数未改变
    # =====================================

    for parameter, old in zip(
        frozen_params,
        frozen_before,
    ):

        assert torch.equal(
            parameter,
            old,
        )

    # =====================================
    # 7. 检查统计信息
    # =====================================

    assert result["num_clients"] == 2
    assert result["total_samples"] == 4

    assert result["normalized_weights"] == [
        0.25,
        0.75,
    ]

    assert result["aggregated_parameter_tensors"] > 0


def test_aggregation_rejects_invalid_sample_counts():

    clients = [
        torch.nn.Linear(4, 2),
        torch.nn.Linear(4, 2),
    ]

    # 样本数量必须与客户端数量一致
    with pytest.raises(ValueError):

        aggregate_client_models(
            clients,
            sample_counts=[10],
        )

    # 不允许零样本客户端参与加权
    with pytest.raises(ValueError):

        aggregate_client_models(
            clients,
            sample_counts=[10, 0],
        )

    # 不允许负权重
    with pytest.raises(ValueError):

        aggregate_client_models(
            clients,
            sample_counts=[10, -5],
        )