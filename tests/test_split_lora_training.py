from pathlib import Path

import torch
import torch.nn as nn

from utils.config import load_config
from models.factory import build_split_models
from models.lora import LoRALinear
from algorithms.split_learning import split_learning_step


def collect_lora_factors(model):
    """
    分别收集模型中所有 LoRA 模块的 A、B 参数。
    """

    a_params = []
    b_params = []

    for module in model.modules():

        if isinstance(module, LoRALinear):
            a_params.append(module.lora_A)
            b_params.append(module.lora_B)

    return a_params, b_params


def calculate_grad_norm(parameters):
    """
    计算一组参数的整体梯度范数。
    """

    gradients = [
        p.grad.detach()
        for p in parameters
        if p.grad is not None
    ]

    if not gradients:
        return 0.0

    squared_norm = sum(
        grad.pow(2).sum()
        for grad in gradients
    )

    return squared_norm.sqrt().item()


def clone_parameters(parameters):
    """
    保存参数快照。
    """

    return [
        p.detach().clone()
        for p in parameters
    ]


def parameters_changed(parameters, snapshots):
    """
    判断参数是否发生变化。
    """

    return any(
        not torch.equal(p.detach(), old)
        for p, old in zip(parameters, snapshots)
    )


def test_real_transformer_lora_split_learning():

    torch.manual_seed(123)

    # =====================================
    # 1. 加载配置并创建真实双端模型
    # =====================================

    project_root = Path(__file__).resolve().parents[1]

    config = load_config(
        project_root / "configs" / "cpu_debug.yaml"
    )

    client, server = build_split_models(config)

    # 使用 eval 关闭 Dropout，但不影响梯度计算
    client.eval()
    server.eval()

    # =====================================
    # 2. 收集客户端和服务器 LoRA 参数
    # =====================================

    client_a, client_b = collect_lora_factors(client)
    server_a, server_b = collect_lora_factors(server)

    assert len(client_a) > 0
    assert len(client_b) > 0
    assert len(server_a) > 0
    assert len(server_b) > 0

    # =====================================
    # 3. 创建独立优化器
    # =====================================

    client_optimizer = torch.optim.SGD(
        filter(
            lambda p: p.requires_grad,
            client.parameters()
        ),
        lr=0.1,
    )

    server_optimizer = torch.optim.SGD(
        filter(
            lambda p: p.requires_grad,
            server.parameters()
        ),
        lr=0.1,
    )

    criterion = nn.CrossEntropyLoss()

    # =====================================
    # 4. 准备训练数据
    # =====================================

    input_dim = config["data"]["input_dim"]
    sequence_length = config["data"]["sequence_length"]
    num_classes = config["data"]["num_classes"]

    x = torch.randn(
        4,
        sequence_length,
        input_dim,
    )

    labels = torch.tensor([0, 1, 2, 1])

    # 保存所有冻结参数
    frozen_params = [
        p
        for model in (client, server)
        for p in model.parameters()
        if not p.requires_grad
    ]

    frozen_before = clone_parameters(frozen_params)

    # =====================================
    # 5. 第一次 Split Learning 训练
    # =====================================

    client_a_before = clone_parameters(client_a)
    client_b_before = clone_parameters(client_b)

    server_a_before = clone_parameters(server_a)
    server_b_before = clone_parameters(server_b)

    result1 = split_learning_step(
        client=client,
        server=server,
        x=x,
        labels=labels,
        client_optimizer=client_optimizer,
        server_optimizer=server_optimizer,
        criterion=criterion,
    )

    # 检查损失有效
    assert torch.isfinite(
        torch.tensor(result1["loss"])
    )

    # 检查四组参数都参与了反向传播
    all_lora_params = (
        client_a + client_b +
        server_a + server_b
    )

    assert all(
        p.grad is not None
        for p in all_lora_params
    )

    # 第一次更新后，B 应当获得非零梯度
    client_b_grad_norm = calculate_grad_norm(client_b)
    server_b_grad_norm = calculate_grad_norm(server_b)

    assert client_b_grad_norm > 1e-12
    assert server_b_grad_norm > 1e-12

    # 第一次更新后，B 应当发生变化
    assert parameters_changed(
        client_b,
        client_b_before
    )

    assert parameters_changed(
        server_b,
        server_b_before
    )

    # 初始 B=0，因此第一次更新时 A 应保持不变
    assert not parameters_changed(
        client_a,
        client_a_before
    )

    assert not parameters_changed(
        server_a,
        server_a_before
    )

    # =====================================
    # 6. 第二次 Split Learning 训练
    # =====================================

    client_a_before_second = clone_parameters(client_a)
    server_a_before_second = clone_parameters(server_a)

    result2 = split_learning_step(
        client=client,
        server=server,
        x=x,
        labels=labels,
        client_optimizer=client_optimizer,
        server_optimizer=server_optimizer,
        criterion=criterion,
    )

    assert torch.isfinite(
        torch.tensor(result2["loss"])
    )

    # 第二次训练后，A 和 B 都应该有非零梯度
    client_a_grad_norm = calculate_grad_norm(client_a)
    client_b_grad_norm = calculate_grad_norm(client_b)

    server_a_grad_norm = calculate_grad_norm(server_a)
    server_b_grad_norm = calculate_grad_norm(server_b)

    assert client_a_grad_norm > 1e-12
    assert client_b_grad_norm > 1e-12

    assert server_a_grad_norm > 1e-12
    assert server_b_grad_norm > 1e-12

    # A 参数应该在第二次更新后发生变化
    assert parameters_changed(
        client_a,
        client_a_before_second
    )

    assert parameters_changed(
        server_a,
        server_a_before_second
    )

    # =====================================
    # 7. 检查冻结参数没有被更新
    # =====================================

    for parameter, old_value in zip(
        frozen_params,
        frozen_before
    ):
        assert torch.equal(
            parameter.detach(),
            old_value
        )