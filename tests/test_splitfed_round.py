from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from utils.config import load_config
from models.factory import build_federated_models
from algorithms.splitfed import train_splitfed_round


def get_trainable_parameters(model):
    return {
        name: parameter
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    }


def clone_trainable_parameters(model):
    return {
        name: parameter.detach().clone()
        for name, parameter in get_trainable_parameters(model).items()
    }


def test_complete_splitfed_round():

    torch.manual_seed(123)

    # =====================================
    # 1. 加载配置
    # =====================================

    project_root = Path(__file__).resolve().parents[1]

    config = load_config(
        project_root / "configs" / "cpu_debug.yaml"
    )

    # 本测试使用两个客户端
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
                client.parameters()
            ),
            lr=0.1,
        )
        for client in clients
    ]

    server_optimizer = torch.optim.SGD(
        filter(
            lambda p: p.requires_grad,
            server.parameters()
        ),
        lr=0.1,
    )

    # =====================================
    # 4. 创建不同规模的客户端数据集
    # =====================================

    sample_counts = [8, 12]

    client_loaders = []

    for client_id, num_samples in enumerate(sample_counts):

        x = torch.randn(
            num_samples,
            sequence_length,
            input_dim,
        ) + client_id * 0.8

        labels = torch.arange(num_samples) % num_classes

        dataset = TensorDataset(x, labels)

        loader = DataLoader(
            dataset,
            batch_size=4,
            shuffle=False,
        )

        client_loaders.append(loader)

    # =====================================
    # 5. 保存更新前的模型参数
    # =====================================

    clients_before = [
        clone_trainable_parameters(client)
        for client in clients
    ]

    server_before = clone_trainable_parameters(server)

    # =====================================
    # 6. 执行完整 SplitFedLoRA Round
    # =====================================

    server_batch_sizes = []

    hook = server.register_forward_pre_hook(
        lambda module, inputs: server_batch_sizes.append(
            inputs[0].shape[0]
        )
    )

    result = train_splitfed_round(
        clients=clients,
        server=server,
        client_loaders=client_loaders,
        client_optimizers=client_optimizers,
        server_optimizer=server_optimizer,
        criterion=nn.CrossEntropyLoss(),
        device="cpu",
    )

    hook.remove()

    training_stats = result["training"]
    aggregation_stats = result["aggregation"]

    # =====================================
    # 7. 验证本地训练统计
    # =====================================

    assert training_stats["client_examples"] == [8, 12]

    assert training_stats["client_steps"] == [2, 3]

    assert training_stats["total_steps"] == 5

    assert training_stats["total_examples"] == 20

    assert torch.isfinite(
        torch.tensor(training_stats["mean_loss"])
    )

    # =====================================
    # 8. 验证聚合权重
    # =====================================

    assert aggregation_stats["num_clients"] == 2

    assert aggregation_stats["normalized_weights"] == [
        0.4,
        0.6,
    ]

    assert aggregation_stats["total_samples"] == 20

    # =====================================
    # 9. 验证聚合后的客户端参数一致
    # =====================================

    params0 = get_trainable_parameters(clients[0])
    params1 = get_trainable_parameters(clients[1])

    assert params0.keys() == params1.keys()

    for name in params0:

        assert torch.equal(
            params0[name],
            params1[name],
        )

    # =====================================
    # 10. 验证客户端参数确实发生变化
    # =====================================

    for client, old_parameters in zip(
        clients,
        clients_before,
    ):

        current_parameters = get_trainable_parameters(client)

        assert any(
            not torch.equal(
                current_parameters[name].detach(),
                old_value,
            )
            for name, old_value in old_parameters.items()
        )

    # =====================================
    # 11. 验证共享服务器确实发生更新
    # =====================================

    server_after = get_trainable_parameters(server)

    assert any(
        not torch.equal(
            server_after[name].detach(),
            old_value,
        )
        for name, old_value in server_before.items()
    )

    # Client 1 有8个样本，Client 2有12个样本。
    # Batch Size均为4。
    #
    # 第一次：4 + 4 = 8
    # 第二次：4 + 4 = 8
    # 第三次：Client 1已耗尽，只有Client 2的4个样本

    assert server_batch_sizes == [8, 8, 4]

    # 客户端一共执行5个Batch
    assert training_stats["total_steps"] == 5

    # 但服务器只执行了3次全局更新
    assert training_stats["global_steps"] == 3

    assert training_stats["server_updates"] == 3