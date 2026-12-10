import torch
import torch.nn as nn

from models.client import ClientModel
from models.server import ServerModel
from algorithms.split_learning import split_learning_step


def test_split_learning_gradient_transmission():

    torch.manual_seed(123)

    input_dim = 16
    hidden_dim = 16
    num_classes = 3

    # 创建客户端
    client = ClientModel(
        input_dim=input_dim,
        hidden_dim=hidden_dim,
        transformer_block=nn.Identity(),
    )

    # 创建服务器
    server = ServerModel(
        hidden_dim=hidden_dim,
        num_classes=num_classes,
        transformer_block=nn.Identity(),
    )

    # 两端分别使用独立优化器
    client_optimizer = torch.optim.SGD(
        client.parameters(),
        lr=0.01,
    )

    server_optimizer = torch.optim.SGD(
        server.parameters(),
        lr=0.01,
    )

    criterion = nn.CrossEntropyLoss()

    # 构造一个批次的数据
    x = torch.randn(4, 8, input_dim)
    labels = torch.tensor([0, 1, 2, 1])

    # 保存更新前的参数
    client_param_before = (
        client.input_projection.weight.detach().clone()
    )

    server_param_before = (
        server.classifier.weight.detach().clone()
    )

    # 执行一次 Split Learning
    result = split_learning_step(
        client=client,
        server=server,
        x=x,
        labels=labels,
        client_optimizer=client_optimizer,
        server_optimizer=server_optimizer,
        criterion=criterion,
    )

    # 验证输出维度
    assert result["logits"].shape == (4, num_classes)

    assert result["hidden_states"].shape == (
        4, 8, hidden_dim
    )

    assert result["cut_gradient"].shape == (
        4, 8, hidden_dim
    )

    # 验证损失有效
    assert torch.isfinite(torch.tensor(result["loss"]))

    # 验证两端参数均发生更新
    assert not torch.allclose(
        client.input_projection.weight,
        client_param_before,
    )

    assert not torch.allclose(
        server.classifier.weight,
        server_param_before,
    )


def test_split_learning_gradient_is_finite():

    torch.manual_seed(456)

    client = ClientModel(
        input_dim=16,
        hidden_dim=16,
        transformer_block=nn.Identity(),
    )

    server = ServerModel(
        hidden_dim=16,
        num_classes=3,
        transformer_block=nn.Identity(),
    )

    client_optimizer = torch.optim.SGD(
        client.parameters(),
        lr=0.01,
    )

    server_optimizer = torch.optim.SGD(
        server.parameters(),
        lr=0.01,
    )

    result = split_learning_step(
        client=client,
        server=server,
        x=torch.randn(4, 8, 16),
        labels=torch.tensor([0, 1, 2, 1]),
        client_optimizer=client_optimizer,
        server_optimizer=server_optimizer,
        criterion=nn.CrossEntropyLoss(),
    )

    assert torch.isfinite(result["cut_gradient"]).all()