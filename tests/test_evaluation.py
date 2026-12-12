import torch
import torch.nn as nn

from torch.utils.data import DataLoader, TensorDataset

from metrics.evaluation import evaluate_splitfed
from models.client import ClientModel
from models.server import ServerModel


def make_models():

    client = ClientModel(
        input_dim=4,
        hidden_dim=8,
        transformer_block=nn.Identity(),
    )

    server = ServerModel(
        hidden_dim=8,
        num_classes=2,
        transformer_block=nn.Identity(),
    )

    return client, server


def test_evaluate_splitfed_returns_metrics():

    torch.manual_seed(0)

    client, server = make_models()

    features = torch.randn(16, 4, 4)
    labels = torch.randint(0, 2, (16,))

    loader = DataLoader(
        TensorDataset(features, labels),
        batch_size=4,
    )

    client.train()

    result = evaluate_splitfed(
        client=client,
        server=server,
        loader=loader,
        criterion=nn.CrossEntropyLoss(),
        device="cpu",
    )

    assert set(result) == {
        "test_loss",
        "test_accuracy",
        "num_examples",
    }

    assert result["num_examples"] == 16

    assert 0.0 <= result["test_accuracy"] <= 1.0

    assert result["test_loss"] >= 0.0

    # 评估后恢复原来的训练模式
    assert client.training is True
    assert server.training is True


def test_evaluate_splitfed_rejects_empty_loader():

    client, server = make_models()

    loader = DataLoader(
        TensorDataset(
            torch.zeros(0, 4, 4),
            torch.zeros(0, dtype=torch.long),
        ),
        batch_size=4,
    )

    try:
        evaluate_splitfed(
            client=client,
            server=server,
            loader=loader,
            criterion=nn.CrossEntropyLoss(),
        )

    except ValueError as error:
        assert "empty" in str(error).lower()

    else:
        raise AssertionError("Expected ValueError")
