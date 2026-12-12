import pytest
import torch
import torch.nn as nn

from models.client import ClientModel
from models.server import ServerModel


def test_client_server_forward():

    torch.manual_seed(123)

    input_dim = 16
    hidden_dim = 16
    num_classes = 3

    # 暂时使用 Identity 验证两端模型的接口和维度
    # 下一步再接入真正的 TransformerBlock
    client = ClientModel(
        input_dim=input_dim,
        hidden_dim=hidden_dim,
        transformer_block=nn.Identity(),
    )

    server = ServerModel(
        hidden_dim=hidden_dim,
        num_classes=num_classes,
        transformer_block=nn.Identity(),
    )

    x = torch.randn(4, 8, input_dim)

    # 客户端前向传播
    hidden_states = client(x)

    assert hidden_states.shape == (4, 8, hidden_dim)

    # 服务器前向传播
    logits = server(hidden_states)

    assert logits.shape == (4, num_classes)


def test_client_positional_embedding_is_optional():

    client = ClientModel(
        input_dim=16,
        hidden_dim=16,
        transformer_block=nn.Identity(),
    )

    assert client.position_embedding is None


def test_client_positional_embedding_shape():

    client = ClientModel(
        input_dim=16,
        hidden_dim=16,
        transformer_block=nn.Identity(),
        sequence_length=8,
    )

    assert client.position_embedding is not None

    assert client.position_embedding.shape == (
        1,
        8,
        16,
    )


def test_client_invalid_input_dimension():

    client = ClientModel(
        input_dim=16,
        hidden_dim=16,
        transformer_block=nn.Identity(),
    )

    x = torch.randn(4, 8, 32)

    with pytest.raises(ValueError):
        client(x)


def test_server_invalid_input_dimension():

    server = ServerModel(
        hidden_dim=16,
        num_classes=3,
        transformer_block=nn.Identity(),
    )

    hidden_states = torch.randn(4, 8, 32)

    with pytest.raises(ValueError):
        server(hidden_states)