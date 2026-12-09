from typing import Sequence

import torch
import torch.nn as nn
from torch.optim import Optimizer

from algorithms.split_learning import split_learning_step


def train_federated_round(
    clients: Sequence[nn.Module],
    server: nn.Module,
    client_loaders: Sequence,
    client_optimizers: Sequence[Optimizer],
    server_optimizer: Optimizer,
    criterion: nn.Module,
    device: torch.device | str = "cpu",
    max_batches_per_client: int | None = None,
):
    """
    执行一轮多客户端 Split Learning 训练。

    训练机制：
        1. 客户端依次训练。
        2. 所有客户端共享同一个 Server。
        3. 每个 batch 完成后分别更新客户端和服务器。
        4. 每个客户端遍历自己的 DataLoader。

    Args:
        clients:
            客户端模型列表。

        server:
            所有客户端共享的服务器模型。

        client_loaders:
            每个客户端自己的 DataLoader。

        client_optimizers:
            每个客户端独立的优化器。

        server_optimizer:
            共享服务器的优化器。

        criterion:
            损失函数。

        device:
            训练设备。

        max_batches_per_client:
            每个客户端最多训练多少个 batch。
            None 表示遍历完整个 DataLoader。

    Returns:
        包含各客户端训练损失和训练步数的字典。
    """

    # =====================================
    # 1. 检查输入
    # =====================================

    num_clients = len(clients)

    if num_clients == 0:
        raise ValueError("At least one client is required.")

    if len(client_loaders) != num_clients:
        raise ValueError(
            "The number of client_loaders must match clients."
        )

    if len(client_optimizers) != num_clients:
        raise ValueError(
            "The number of client_optimizers must match clients."
        )

    if max_batches_per_client is not None:
        if max_batches_per_client < 1:
            raise ValueError(
                "max_batches_per_client must be >= 1."
            )

    device = torch.device(device)

    # =====================================
    # 2. 设置训练模式
    # =====================================

    for client in clients:
        client.train()

    server.train()

    # =====================================
    # 3. 初始化记录
    # =====================================

    client_losses = []
    client_steps = []
    client_examples = []

    total_loss = 0.0
    total_examples = 0

    # =====================================
    # 4. 依次训练每个客户端
    # =====================================

    for client_id in range(num_clients):

        client = clients[client_id]
        loader = client_loaders[client_id]
        optimizer = client_optimizers[client_id]

        client_loss_sum = 0.0
        client_example_count = 0
        client_step_count = 0

        # 遍历当前客户端的数据
        for batch in loader:

            if not isinstance(batch, (tuple, list)) or len(batch) < 2:
                raise ValueError(
                    "Each batch must contain at least (inputs, labels)."
                )

            x, labels = batch[0], batch[1]

            x = x.to(device)
            labels = labels.to(device)

            # 执行一次 Split Learning
            result = split_learning_step(
                client=client,
                server=server,
                x=x,
                labels=labels,
                client_optimizer=optimizer,
                server_optimizer=server_optimizer,
                criterion=criterion,
            )

            batch_size = labels.shape[0]
            loss = result["loss"]

            client_loss_sum += loss * batch_size
            client_example_count += batch_size
            client_step_count += 1

            total_loss += loss * batch_size
            total_examples += batch_size

            if (
                max_batches_per_client is not None
                and client_step_count >= max_batches_per_client
            ):
                break

        if client_step_count == 0:
            raise ValueError(
                f"Client {client_id} has an empty DataLoader."
            )

        client_losses.append(
            client_loss_sum / client_example_count
        )

        client_steps.append(client_step_count)
        client_examples.append(client_example_count)

    # =====================================
    # 5. 返回本轮统计结果
    # =====================================

    return {
        "client_losses": client_losses,
        "client_steps": client_steps,
        "client_examples": client_examples,
        "total_steps": sum(client_steps),
        "total_examples": total_examples,
        "mean_loss": total_loss / total_examples,
    }