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