from pathlib import Path

import torch
import torch.nn as nn

from torch.utils.data import DataLoader, TensorDataset

from utils.config import load_config
from models.factory import build_federated_models

from algorithms.splitfed import train_splitfed_round


def make_loader(
    count,
    sequence_length,
    input_dim,
    num_classes,
    offset=0.0,
):
    """
    创建可复现的测试 DataLoader。
    """

    x = torch.randn(
        count,
        sequence_length,
        input_dim,
    ) + offset

    labels = (
        torch.arange(count) % num_classes
    )

    dataset = TensorDataset(x, labels)

    return DataLoader(
        dataset,
        batch_size=4,
        shuffle=False,
    )


def test_round_diagnostics_integration():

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
    num_classes = config["data"]["num_classes"]

    # =====================================
    # 2. 创建客户端和共享服务器
    # =====================================

    clients, server = build_federated_models(config)

    # =====================================
    # 3. 创建独立优化器
    # =====================================

    client_optimizers = [
        torch.optim.SGD(
            filter(
                lambda p: p.requires_grad,
                client.parameters(),
            ),
            lr=0.1,
        )
        for client in clients
    ]

    server_optimizer = torch.optim.SGD(
        filter(
            lambda p: p.requires_grad,
            server.parameters(),
        ),
        lr=0.1,
    )

    # =====================================
    # 4. 创建训练数据和固定 Probe 数据
    # =====================================

    client_loaders = [
        make_loader(
            count=8,
            sequence_length=sequence_length,
            input_dim=input_dim,
            num_classes=num_classes,
            offset=i * 0.8,
        )
        for i in range(2)
    ]

    probe_loaders = [
        make_loader(
            count=8,
            sequence_length=sequence_length,
            input_dim=input_dim,
            num_classes=num_classes,
            offset=i * 0.8,
        )
        for i in range(2)
    ]

    # =====================================
    # 5. 执行带机制诊断的完整 Round
    # =====================================

    result = train_splitfed_round(
        clients=clients,
        server=server,
        client_loaders=client_loaders,
        client_optimizers=client_optimizers,
        server_optimizer=server_optimizer,
        criterion=nn.CrossEntropyLoss(),
        device="cpu",
        record_diagnostics=True,
        probe_loaders=probe_loaders,
    )

    # =====================================
    # 6. 检查训练和聚合
    # =====================================

    assert result["training"]["total_examples"] == 16

    assert result["aggregation"]["num_clients"] == 2

    assert result["aggregation"]["total_samples"] == 16

    # =====================================
    # 7. 检查三个诊断时间点
    # =====================================

    diagnostics = result["diagnostics"]

    assert diagnostics is not None

    assert "round_start" in diagnostics

    assert "pre_aggregation" in diagnostics

    assert "post_aggregation" in diagnostics

    # =====================================
    # 8. 检查两种变化记录
    # =====================================

    assert "local_training_change" in diagnostics

    assert "aggregation_change" in diagnostics

    # =====================================
    # 9. 检查表示变化
    # =====================================

    aggregation_change = diagnostics[
        "aggregation_change"
    ]

    assert aggregation_change["mean_shift"].shape == (2,)

    assert aggregation_change["variance_shift"].shape == (2,)

    assert aggregation_change["covariance_shift"].shape == (2,)

    # =====================================
    # 10. 检查梯度变化
    # =====================================

    assert aggregation_change[
        "gradient_shift"
    ].shape == (2,)

    assert aggregation_change[
        "gradient_direction_similarity"
    ].shape == (2,)

    assert torch.isfinite(
        aggregation_change["mean_shift"]
    ).all()

    assert torch.isfinite(
        aggregation_change["gradient_shift"]
    ).all()

    # =====================================
    # 11. 检查聚合后客户端参数一致
    # =====================================

    params0 = dict(clients[0].named_parameters())
    params1 = dict(clients[1].named_parameters())

    for name in params0:

        assert torch.equal(
            params0[name],
            params1[name],
        )


def test_round_diagnostics_can_be_disabled():

    project_root = Path(__file__).resolve().parents[1]

    config = load_config(
        project_root / "configs" / "cpu_train.yaml"
    )

    config["data"]["num_clients"] = 2

    clients, server = build_federated_models(config)

    optimizers = [
        torch.optim.SGD(
            filter(
                lambda p: p.requires_grad,
                client.parameters(),
            ),
            lr=0.1,
        )
        for client in clients
    ]

    server_optimizer = torch.optim.SGD(
        filter(
            lambda p: p.requires_grad,
            server.parameters(),
        ),
        lr=0.1,
    )

    input_dim = config["data"]["input_dim"]
    sequence_length = config["data"]["sequence_length"]
    num_classes = config["data"]["num_classes"]

    loaders = [
        make_loader(
            count=4,
            sequence_length=sequence_length,
            input_dim=input_dim,
            num_classes=num_classes,
            offset=i * 0.5,
        )
        for i in range(2)
    ]

    result = train_splitfed_round(
        clients=clients,
        server=server,
        client_loaders=loaders,
        client_optimizers=optimizers,
        server_optimizer=server_optimizer,
        criterion=nn.CrossEntropyLoss(),
        record_diagnostics=False,
    )

    assert result["diagnostics"] is None