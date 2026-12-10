import torch
import torch.nn as nn


def split_learning_step(
    client,
    server,
    x,
    labels,
    client_optimizer,
    server_optimizer,
    criterion,
):
    """
    执行一次 Split Learning 训练步骤。

    Args:
        client: 客户端模型
        server: 服务器模型
        x: 客户端输入
        labels: 真实标签
        client_optimizer: 客户端优化器
        server_optimizer: 服务器优化器
        criterion: 损失函数

    Returns:
        loss_value: 当前批次损失
        logits: 模型预测结果
        hidden_states: 客户端产生的中间表示
        cut_gradient: 服务器传回客户端的中间梯度
    """

    # 1. 清空两端优化器中的历史梯度
    client_optimizer.zero_grad(set_to_none=True)
    server_optimizer.zero_grad(set_to_none=True)

    # 2. 客户端前向传播
    hidden_states = client(x)

    # 3. 模拟中间表示传输
    # detach 切断客户端计算图
    # requires_grad 允许服务器计算中间表示的梯度
    server_input = (
        hidden_states.detach().requires_grad_(True)
    )

    # 4. 服务器前向传播
    logits = server(server_input)

    # 5. 计算损失
    loss = criterion(logits, labels)

    # 6. 服务器反向传播
    loss.backward()

    # 7. 获取服务器计算出的中间表示梯度
    cut_gradient = server_input.grad.detach().clone()

    # 8. 将梯度传回客户端
    hidden_states.backward(cut_gradient)

    # 9. 分别更新两端参数
    client_optimizer.step()
    server_optimizer.step()

    return {
        "loss": loss.item(),
        "logits": logits.detach(),
        "hidden_states": hidden_states.detach(),
        "cut_gradient": cut_gradient,
    }


def split_learning_step_concatenated(
    clients,
    batches,
    server,
    client_optimizers,
    server_optimizer,
    criterion,
    device="cpu",
):
    """
    多客户端激活值拼接式 Split Learning。

    一个全局步骤中：
        1. 所有参与客户端分别计算中间表示。
        2. 拼接所有中间表示。
        3. 共享服务器统一前向和反向传播。
        4. 按客户端拆分中间表示梯度。
        5. 各客户端分别反向传播。
        6. 每个参与客户端更新一次，服务器更新一次。

    Args:
        clients:
            当前参与训练的客户端模型列表。

        batches:
            当前参与客户端对应的 batch 列表。
            每个 batch 为 (x, labels)。

        server:
            共享服务器模型。

        client_optimizers:
            当前参与客户端对应的优化器列表。

        server_optimizer:
            共享服务器优化器。

        criterion:
            损失函数，使用 mean reduction。

        device:
            计算设备。

    Returns:
        loss:
            拼接批次的整体损失。

        client_losses:
            各客户端在当前 batch 上的损失。

        batch_sizes:
            各客户端的 batch 大小。

        hidden_states:
            各客户端产生的中间表示。

        cut_gradients:
            从服务器传回各客户端的梯度。
    """

    # =====================================
    # 1. 检查输入
    # =====================================

    num_clients = len(clients)

    if num_clients == 0:
        raise ValueError("At least one client is required.")

    if len(batches) != num_clients:
        raise ValueError(
            "batches length must match clients."
        )

    if len(client_optimizers) != num_clients:
        raise ValueError(
            "client_optimizers length must match clients."
        )

    if getattr(criterion, "reduction", "mean") != "mean":
        raise ValueError(
            "criterion must use mean reduction."
        )

    device = torch.device(device)

    # =====================================
    # 2. 清空梯度
    # =====================================

    for optimizer in client_optimizers:
        optimizer.zero_grad(set_to_none=True)

    server_optimizer.zero_grad(set_to_none=True)

    # =====================================
    # 3. 客户端分别计算中间表示
    # =====================================

    hidden_states_list = []
    labels_list = []
    batch_sizes = []

    for client, batch in zip(clients, batches):

        if not isinstance(batch, (tuple, list)) or len(batch) < 2:
            raise ValueError(
                "Each batch must contain (inputs, labels)."
            )

        x, labels = batch[0], batch[1]

        x = x.to(device)
        labels = labels.to(device)

        hidden_states = client(x)

        hidden_states_list.append(hidden_states)
        labels_list.append(labels)

        batch_sizes.append(labels.shape[0])

    # =====================================
    # 4. 拼接客户端中间表示和标签
    # =====================================

    hidden_states_cat = torch.cat(
        hidden_states_list,
        dim=0,
    )

    labels_cat = torch.cat(
        labels_list,
        dim=0,
    )

    # =====================================
    # 5. 服务器接收拼接后的中间表示
    # =====================================

    server_input = (
        hidden_states_cat.detach()
        .requires_grad_(True)
    )

    # 服务器只执行一次前向传播
    logits = server(server_input)

    # 计算所有客户端共同组成的批次损失
    loss = criterion(
        logits,
        labels_cat,
    )

    # =====================================
    # 6. 服务器统一反向传播
    # =====================================

    loss.backward()

    if server_input.grad is None:
        raise RuntimeError(
            "Server failed to produce cut-layer gradients."
        )

    cut_gradient_cat = server_input.grad.detach()

    # =====================================
    # 7. 按客户端原始 Batch 大小拆分梯度
    # =====================================

    cut_gradients = torch.split(
        cut_gradient_cat,
        batch_sizes,
        dim=0,
    )

    # =====================================
    # 8. 客户端分别反向传播
    # =====================================

   # 所有参与客户端的总样本数
    total_batch_size = sum(batch_sizes)

    for hidden_states, cut_gradient, batch_size in zip(
        hidden_states_list,
        cut_gradients,
        batch_sizes,
    ):

        # 将全局平均损失对应的梯度
        # 转换为该客户端本地平均损失对应的梯度
        scale = total_batch_size / batch_size

        client_gradient = cut_gradient * scale

        hidden_states.backward(client_gradient)

    # =====================================
    # 9. 更新客户端和共享服务器
    # =====================================

    for optimizer in client_optimizers:
        optimizer.step()

    # 服务器在这一全局步骤中只更新一次
    server_optimizer.step()

    # =====================================
    # 10. 计算各客户端独立的 Loss 统计
    # =====================================

    logits_list = torch.split(
        logits.detach(),
        batch_sizes,
        dim=0,
    )

    client_losses = []

    with torch.no_grad():

        for client_logits, labels in zip(
            logits_list,
            labels_list,
        ):

            client_loss = criterion(
                client_logits,
                labels,
            )

            client_losses.append(
                client_loss.item()
            )

    return {
        "loss": loss.item(),
        "client_losses": client_losses,
        "batch_sizes": batch_sizes,
        "logits": logits.detach(),
        "hidden_states": [
            h.detach()
            for h in hidden_states_list
        ],
        "cut_gradients": [
            g.detach()
            for g in cut_gradients
        ],
    }