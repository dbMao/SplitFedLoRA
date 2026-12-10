import copy

import torch
import torch.nn as nn

from models.client import ClientModel
from models.server import ServerModel

from algorithms.split_learning import (
    split_learning_step_concatenated,
)


def test_client_gradient_matches_local_mean_loss():

    torch.manual_seed(321)

    input_dim = 2
    hidden_dim = 4
    num_classes = 2
    learning_rate = 0.01

    # 创建两个客户端和一个服务器
    clients = [
        ClientModel(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            transformer_block=nn.Identity(),
        )
        for _ in range(2)
    ]

    server = ServerModel(
        hidden_dim=hidden_dim,
        num_classes=num_classes,
        transformer_block=nn.Identity(),
    )

    # 复制一套模型，作为独立本地梯度计算的参考
    reference_client = copy.deepcopy(clients[0])
    reference_server = copy.deepcopy(server)

    # 两个客户端使用不同 Batch Size
    x1 = torch.randn(2, 3, input_dim)
    y1 = torch.tensor([0, 1])

    x2 = torch.randn(3, 3, input_dim)
    y2 = torch.tensor([1, 0, 1])

    criterion = nn.CrossEntropyLoss()

    # ---------------------------------
    # 1. 计算客户端 1 的本地平均损失梯度
    # ---------------------------------

    reference_hidden = reference_client(x1)

    reference_logits = reference_server(
        reference_hidden
    )

    local_loss = criterion(
        reference_logits,
        y1,
    )

    local_loss.backward()

    expected_gradient = (
        reference_client.input_projection.weight.grad
        .detach()
        .clone()
    )

    expected_parameter = (
        clients[0].input_projection.weight.detach()
        - learning_rate * expected_gradient
    )

    # ---------------------------------
    # 2. 执行拼接式 Split Learning
    # ---------------------------------

    client_optimizers = [
        torch.optim.SGD(
            client.parameters(),
            lr=learning_rate,
        )
        for client in clients
    ]

    server_optimizer = torch.optim.SGD(
        server.parameters(),
        lr=learning_rate,
    )

    split_learning_step_concatenated(
        clients=clients,
        batches=[
            (x1, y1),
            (x2, y2),
        ],
        server=server,
        client_optimizers=client_optimizers,
        server_optimizer=server_optimizer,
        criterion=criterion,
        device="cpu",
    )

    # ---------------------------------
    # 3. 比较两种方式的客户端参数更新
    # ---------------------------------

    actual_parameter = (
        clients[0].input_projection.weight.detach()
    )

    assert torch.allclose(
        actual_parameter,
        expected_parameter,
        atol=1e-6,
        rtol=1e-5,
    )