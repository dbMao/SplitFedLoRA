from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from utils.config import load_config
from models.factory import build_federated_models
from algorithms.federated_split import train_federated_round


def parameters_changed(model, old_parameters):
    return any(
        not torch.equal(p.detach(), old)
        for p, old in zip(
            model.parameters(),
            old_parameters,
        )
    )


def clone_parameters(model):
    return [
        p.detach().clone()
        for p in model.parameters()
    ]


def test_federated_split_training_round():

    torch.manual_seed(123)

    # =====================================
    # 1. 加载配置
    # =====================================

    project_root = Path(__file__).resolve().parents[1]

    config = load_config(
        project_root / "configs" / "cpu_train.yaml"
    )

    num_clients = config["data"]["num_clients"]
    input_dim = config["data"]["input_dim"]
    sequence_length = config["data"]["sequence_length"]
    num_classes = config["data"]["num_classes"]

    # =====================================
    # 2. 创建多客户端和共享服务器
    # =====================================

    clients, server = build_federated_models(config)

    # =====================================
    # 3. 创建独立的客户端优化器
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

    # 所有客户端共享同一个服务器优化器
    server_optimizer = torch.optim.SGD(
        filter(
            lambda p: p.requires_grad,
            server.parameters(),
        ),
        lr=0.1,
    )

    criterion = nn.CrossEntropyLoss()

    # =====================================
    # 4. 构造每个客户端的独立数据
    # =====================================

    client_loaders = []

    for client_id in range(num_clients):

        # 不同客户端使用不同的数据分布
        x = (
            torch.randn(
                8,
                sequence_length,
                input_dim,
            )
            + client_id * 0.8
        )

        labels = torch.randint(
            low=0,
            high=num_classes,
            size=(8,),
        )

        dataset = TensorDataset(x, labels)

        loader = DataLoader(
            dataset,
            batch_size=4,
            shuffle=False,
        )

        client_loaders.append(loader)

    # =====================================
    # 5. 保存更新前的参数
    # =====================================

    clients_before = [
        clone_parameters(client)
        for client in clients
    ]

    server_before = clone_parameters(server)

    # =====================================
    # 6. 执行一轮多客户端训练
    # =====================================

    server_batch_sizes = []

    hook = server.register_forward_pre_hook(
        lambda module, inputs: server_batch_sizes.append(
            inputs[0].shape[0]
        )
    )

    result = train_federated_round(
        clients=clients,
        server=server,
        client_loaders=client_loaders,
        client_optimizers=client_optimizers,
        server_optimizer=server_optimizer,
        criterion=criterion,
        device="cpu",
    )

    hook.remove()
    # =====================================
    # 7. 验证训练统计结果
    # =====================================

    assert result["total_steps"] == num_clients * 2

    assert result["total_examples"] == num_clients * 8

    assert len(result["client_losses"]) == num_clients

    assert len(result["client_steps"]) == num_clients
    # 每个客户端每个 Batch 都有 4 个样本，
    # 每个全局步骤拼接后的样本数为 num_clients * 4。
    expected_server_batch = num_clients * 4

    assert server_batch_sizes == [
        expected_server_batch,
        expected_server_batch,
    ]

    # 服务器只更新两次，而不是每个客户端一次。
    assert result["global_steps"] == 2

    assert result["server_updates"] == 2

    # 每个客户端执行两个 Batch。
    assert result["total_steps"] == num_clients * 2

    assert all(
            torch.isfinite(torch.tensor(loss))
            for loss in result["client_losses"]
        )
    # =====================================
    # 8. 验证每个客户端都发生更新
    # =====================================

    for client, old_parameters in zip(
        clients,
        clients_before,
    ):
        assert parameters_changed(
            client,
            old_parameters,
        )

    # =====================================
    # 9. 验证共享服务器发生更新
    # =====================================

    assert parameters_changed(
        server,
        server_before,
    )


def test_federated_split_rejects_mismatched_inputs():

    project_root = Path(__file__).resolve().parents[1]

    config = load_config(
        project_root / "configs" / "cpu_train.yaml"
    )

    clients, server = build_federated_models(config)

    optimizer = torch.optim.SGD(
        clients[0].parameters(),
        lr=0.1,
    )

    server_optimizer = torch.optim.SGD(
        server.parameters(),
        lr=0.1,
    )

    with torch.no_grad():

        try:
            train_federated_round(
                clients=clients,
                server=server,
                client_loaders=[],
                client_optimizers=[optimizer] * len(clients),
                server_optimizer=server_optimizer,
                criterion=nn.CrossEntropyLoss(),
            )

        except ValueError:
            pass

        else:
            raise AssertionError(
                "Expected ValueError for mismatched inputs."
            )