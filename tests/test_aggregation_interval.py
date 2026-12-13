import json

import torch
import torch.nn as nn

from torch.utils.data import DataLoader, TensorDataset

from algorithms.splitfed import train_splitfed_round
from experiments.core import run_single_experiment
from experiments.runner import run_splitfed_experiment
from models.factory import build_federated_models

from tests.helpers import make_toy_bundle, make_toy_config


def make_loader(
    count,
    sequence_length,
    input_dim,
    num_classes,
    offset=0.0,
):
    x = torch.randn(
        count,
        sequence_length,
        input_dim,
    ) + offset

    labels = torch.arange(count) % num_classes

    return DataLoader(
        TensorDataset(x, labels),
        batch_size=4,
        shuffle=False,
    )


def trainable_parameters(model):
    return {
        name: parameter
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    }


def parameters_equal(model_a, model_b):
    params_a = trainable_parameters(model_a)
    params_b = trainable_parameters(model_b)

    if params_a.keys() != params_b.keys():
        return False

    return all(
        torch.equal(params_a[name], params_b[name])
        for name in params_a
    )


def parameters_differ(model_a, model_b):
    return not parameters_equal(model_a, model_b)


def make_setup(seed=123):
    torch.manual_seed(seed)

    config = make_toy_config()
    config["data"]["num_clients"] = 2

    clients, server = build_federated_models(config)

    client_optimizers = [
        torch.optim.SGD(
            filter(
                lambda p: p.requires_grad,
                client.parameters(),
            ),
            lr=0.1,
        )
        for client in clients
    ]

    server_optimizer = torch.optim.SGD(
        filter(
            lambda p: p.requires_grad,
            server.parameters(),
        ),
        lr=0.1,
    )

    input_dim = config["data"]["input_dim"]
    sequence_length = config["data"]["sequence_length"]
    num_classes = config["data"]["num_classes"]

    loaders = [
        make_loader(
            count=8,
            sequence_length=sequence_length,
            input_dim=input_dim,
            num_classes=num_classes,
            offset=i * 0.8,
        )
        for i in range(2)
    ]

    probe_loaders = [
        make_loader(
            count=8,
            sequence_length=sequence_length,
            input_dim=input_dim,
            num_classes=num_classes,
            offset=i * 0.8,
        )
        for i in range(2)
    ]

    return (
        config,
        clients,
        server,
        loaders,
        probe_loaders,
        client_optimizers,
        server_optimizer,
    )


def test_round_without_aggregation_keeps_clients_distinct():

    (
        config,
        clients,
        server,
        loaders,
        probe_loaders,
        client_optimizers,
        server_optimizer,
    ) = make_setup()

    server_before = {
        name: parameter.detach().clone()
        for name, parameter in trainable_parameters(server).items()
    }

    result = train_splitfed_round(
        clients=clients,
        server=server,
        client_loaders=loaders,
        client_optimizers=client_optimizers,
        server_optimizer=server_optimizer,
        criterion=nn.CrossEntropyLoss(),
        device="cpu",
        record_diagnostics=True,
        probe_loaders=probe_loaders,
        aggregate_clients=False,
    )

    assert result["completed"] is True
    assert result["aggregated"] is False
    assert result["aggregation"] is None

    assert parameters_differ(clients[0], clients[1])

    diagnostics = result["diagnostics"]

    assert diagnostics["aggregated"] is False

    aggregation_change = diagnostics["aggregation_change"]

    for name in (
        "mean_shift",
        "variance_shift",
        "covariance_shift",
        "gradient_shift",
        "gradient_norm_change",
    ):
        assert torch.count_nonzero(
            aggregation_change[name]
        ).item() == 0

    # 跳过客户端聚合不影响共享服务器更新
    server_after = trainable_parameters(server)

    assert any(
        not torch.equal(
            server_after[name].detach(),
            value,
        )
        for name, value in server_before.items()
    )


def test_experiment_runner_aggregates_every_two_rounds(tmp_path):

    (
        _,
        clients,
        server,
        loaders,
        _,
        client_optimizers,
        server_optimizer,
    ) = make_setup()

    result = run_splitfed_experiment(
        clients=clients,
        server=server,
        client_loaders=loaders,
        client_optimizers=client_optimizers,
        server_optimizer=server_optimizer,
        criterion=nn.CrossEntropyLoss(),
        num_rounds=5,
        output_dir=tmp_path / "schedule",
        record_diagnostics=False,
        max_batches_per_client=1,
        aggregation_interval=2,
    )

    flags = [
        item["aggregated"]
        for item in result["history"]
    ]

    assert flags == [False, True, False, True, False]

    for item in result["history"]:

        if item["aggregated"]:
            assert item["aggregation"] is not None
        else:
            assert item["aggregation"] is None

    # 第 5 轮是非聚合轮，客户端应保持不同
    assert parameters_differ(clients[0], clients[1])


def test_experiment_runner_clients_match_right_after_aggregation(tmp_path):

    (
        _,
        clients,
        server,
        loaders,
        _,
        client_optimizers,
        server_optimizer,
    ) = make_setup()

    run_splitfed_experiment(
        clients=clients,
        server=server,
        client_loaders=loaders,
        client_optimizers=client_optimizers,
        server_optimizer=server_optimizer,
        criterion=nn.CrossEntropyLoss(),
        num_rounds=2,
        output_dir=tmp_path / "after_aggregation",
        record_diagnostics=False,
        max_batches_per_client=1,
        aggregation_interval=2,
    )

    assert parameters_equal(clients[0], clients[1])


def test_single_experiment_reads_interval_from_config(
    tmp_path,
    monkeypatch,
):

    monkeypatch.setattr(
        "experiments.core.single_run.build_federated_datasets",
        lambda config: make_toy_bundle(config),
    )

    config = make_toy_config()
    config["aggregation"]["interval"] = 2
    config["training"]["rounds"] = 2

    output_dir = tmp_path / "single_interval"

    result = run_single_experiment(
        config=config,
        seed=123,
        output_dir=output_dir,
        num_rounds=2,
        train_batch_size=16,
        probe_batch_size=16,
        client_lr=0.01,
        server_lr=0.01,
        device="cpu",
        record_diagnostics=True,
        stop_after_round=2,
        stop_after_stage="post_aggregation",
        max_batches_per_client=1,
    )

    assert result["summary"]["aggregation_interval"] == 2

    with open(
        output_dir / "metadata.json",
        "r",
        encoding="utf-8",
    ) as file:
        metadata = json.load(file)

    assert metadata["aggregation_interval"] == 2

    with open(
        output_dir / "diagnostics.jsonl",
        "r",
        encoding="utf-8",
    ) as file:
        records = [
            json.loads(line)
            for line in file
            if line.strip()
        ]

    assert len(records) == 2

    assert records[0]["aggregated"] is False
    assert records[0]["diagnostics"]["aggregated"] is False
    assert (
        records[1]["aggregated"] is True
    )
    assert (
        records[1]["diagnostics"]["aggregated"] is True
    )
