import torch
import torch.nn as nn

from algorithms.split_learning import (
    split_learning_step_concatenated,
)


def train_federated_round(
    clients,
    server,
    client_loaders,
    client_optimizers,
    server_optimizer,
    criterion,
    device="cpu",
    max_batches_per_client=None,
):
    """
    执行一个激活值拼接式多客户端 Split Learning Round。

    每个全局步骤：
        1. 从所有尚有数据的客户端获取一个 batch。
        2. 各客户端分别计算中间表示。
        3. 拼接所有客户端中间表示。
        4. 共享服务器统一计算和反向传播。
        5. 拆分梯度并传回各客户端。
        6. 各客户端更新一次，服务器更新一次。

    如果客户端 DataLoader 长度不一致：
        数据耗尽的客户端不再参与后续步骤。
        其他客户端继续正常训练。

    Returns:
        本轮训练统计信息。
    """

    # =====================================
    # 1. 检查输入
    # =====================================

    num_clients = len(clients)

    if num_clients == 0:
        raise ValueError(
            "At least one client is required."
        )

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

    if getattr(criterion, "reduction", "mean") != "mean":
        raise ValueError(
            "criterion must use mean reduction."
        )

    # =====================================
    # 2. 设置训练模式
    # =====================================

    for client in clients:
        client.train()

    server.train()

    # =====================================
    # 3. 创建各客户端数据迭代器
    # =====================================

    client_iterators = [
        iter(loader)
        for loader in client_loaders
    ]

    client_loss_sums = [0.0] * num_clients
    client_examples = [0] * num_clients
    client_steps = [0] * num_clients

    total_loss_sum = 0.0
    total_examples = 0

    global_steps = 0

    # =====================================
    # 4. 激活值拼接式训练
    # =====================================

    while True:

        active_client_ids = []
        active_batches = []

        # ---------------------------------
        # 从每个仍有数据的客户端取一个 batch
        # ---------------------------------

        for client_id in range(num_clients):

            if (
                max_batches_per_client is not None
                and client_steps[client_id] >= max_batches_per_client
            ):
                continue

            try:
                batch = next(
                    client_iterators[client_id]
                )

            except StopIteration:
                continue

            active_client_ids.append(client_id)
            active_batches.append(batch)

        # 所有客户端都没有剩余数据
        if len(active_client_ids) == 0:
            break

        # ---------------------------------
        # 获取当前参与训练的客户端
        # ---------------------------------

        active_clients = [
            clients[i]
            for i in active_client_ids
        ]

        active_optimizers = [
            client_optimizers[i]
            for i in active_client_ids
        ]

        # ---------------------------------
        # 执行一次激活值拼接式训练
        # ---------------------------------

        result = split_learning_step_concatenated(
            clients=active_clients,
            batches=active_batches,
            server=server,
            client_optimizers=active_optimizers,
            server_optimizer=server_optimizer,
            criterion=criterion,
            device=device,
        )

        global_steps += 1

        # ---------------------------------
        # 统计每个客户端的训练结果
        # ---------------------------------

        for client_id, client_loss, batch_size in zip(
            active_client_ids,
            result["client_losses"],
            result["batch_sizes"],
        ):

            client_loss_sums[client_id] += (
                client_loss * batch_size
            )

            client_examples[client_id] += batch_size
            client_steps[client_id] += 1

        # ---------------------------------
        # 统计全局训练结果
        # ---------------------------------

        current_examples = sum(
            result["batch_sizes"]
        )

        total_loss_sum += (
            result["loss"] * current_examples
        )

        total_examples += current_examples

    # =====================================
    # 5. 检查所有客户端是否实际参与训练
    # =====================================

    for client_id, steps in enumerate(client_steps):

        if steps == 0:
            raise ValueError(
                f"Client {client_id} has an empty DataLoader "
                "or did not participate in training."
            )

    # =====================================
    # 6. 计算训练统计信息
    # =====================================

    client_losses = [
        loss_sum / examples
        for loss_sum, examples in zip(
            client_loss_sums,
            client_examples,
        )
    ]

    return {
        "client_losses": client_losses,

        "client_steps": client_steps,

        "client_examples": client_examples,

        # 所有客户端 batch 执行次数之和
        "total_steps": sum(client_steps),

        "total_examples": total_examples,

        "mean_loss": total_loss_sum / total_examples,

        # 服务器前向、反向和更新的次数
        "global_steps": global_steps,

        "server_updates": global_steps,
    }