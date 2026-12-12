import json

import torch
import torch.nn as nn

from torch.utils.data import DataLoader, TensorDataset

from utils.config import load_config

from models.factory import build_federated_models

from experiments.runner import run_splitfed_experiment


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

    labels = (
        torch.arange(count) % num_classes
    )

    dataset = TensorDataset(
        x,
        labels,
    )

    return DataLoader(
        dataset,
        batch_size=4,
        shuffle=False,
    )


def test_experiment_runner_stops_before_aggregation(tmp_path):

    torch.manual_seed(123)

    # =====================================
    # 1. 加载配置
    # =====================================

    from pathlib import Path

    project_root = Path(__file__).resolve().parents[1]

    config = load_config(
        project_root / "configs" / "test_cpu.yaml"
    )

    config["data"]["num_clients"] = 2

    input_dim = config["data"]["input_dim"]

    sequence_length = config["data"]["sequence_length"]

    num_classes = config["data"]["num_classes"]

    # =====================================
    # 2. 创建模型
    # =====================================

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

    # =====================================
    # 3. 创建训练和 Probe 数据
    # =====================================

    client_loaders = [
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

    # =====================================
    # 4. 执行两轮实验
    # =====================================

    result = run_splitfed_experiment(
        clients=clients,
        server=server,
        client_loaders=client_loaders,
        client_optimizers=client_optimizers,
        server_optimizer=server_optimizer,
        criterion=nn.CrossEntropyLoss(),
        num_rounds=5,
        output_dir=tmp_path,
        probe_loaders=probe_loaders,
        device="cpu",
        record_diagnostics=True,
        stop_after_round=2,
        stop_after_stage="pre_aggregation",
    )

    # =====================================
    # 5. 检查停止控制
    # =====================================

    assert result["executed_rounds"] == 2

    assert result["completed_rounds"] == 1

    assert result["stopped_at_round"] == 2

    assert result["stopped_at_stage"] == "pre_aggregation"

    # Round 1 正常完成
    assert result["history"][0]["completed"] is True

    # Round 2 训练完成但没有聚合
    assert result["history"][1]["completed"] is False

    assert result["history"][1]["aggregation"] is None

    # =====================================
    # 6. 检查 CSV 文件
    # =====================================

    csv_path = tmp_path / "metrics.csv"

    assert csv_path.exists()

    csv_lines = csv_path.read_text(
        encoding="utf-8"
    ).splitlines()

    # 表头 + 两轮 × 两个客户端
    assert len(csv_lines) == 5

    # =====================================
    # 7. 检查 JSONL 文件
    # =====================================

    jsonl_path = tmp_path / "diagnostics.jsonl"

    assert jsonl_path.exists()

    json_lines = jsonl_path.read_text(
        encoding="utf-8"
    ).splitlines()

    assert len(json_lines) == 2

    records = [
        json.loads(line)
        for line in json_lines
    ]

    assert records[0]["round"] == 1

    assert records[1]["round"] == 2

    assert records[0]["completed"] is True

    assert records[1]["completed"] is False

    assert (
        "pre_aggregation"
        in records[1]["diagnostics"]
    )

    assert (
        "post_aggregation"
        not in records[1]["diagnostics"]
    )

    # =====================================
    # 8. 检查跨轮轨迹指标
    # =====================================

    first_trajectory = result["history"][0]["trajectory"]

    second_trajectory = result["history"][1]["trajectory"]

    assert set(first_trajectory) == {
        "server_update_norm",
        "server_update_similarity",
        "post_to_next_pre_similarity",
    }

    assert first_trajectory["server_update_norm"] >= 0.0

    # 第 1 轮没有上一轮可比较
    assert first_trajectory["server_update_similarity"] is None

    assert first_trajectory["post_to_next_pre_similarity"] is None

    # 第 2 轮可以和第 1 轮比较
    assert second_trajectory["server_update_similarity"] is not None

    assert (
        second_trajectory["post_to_next_pre_similarity"]
        is not None
    )


def test_experiment_runner_stops_at_round_start(tmp_path):

    project_root = (
        __import__("pathlib").Path(__file__).resolve().parents[1]
    )

    config = load_config(
        project_root / "configs" / "test_cpu.yaml"
    )

    clients, server = build_federated_models(config)

    optimizers = [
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
            count=4,
            sequence_length=sequence_length,
            input_dim=input_dim,
            num_classes=num_classes,
        )
        for _ in clients
    ]

    result = run_splitfed_experiment(
        clients=clients,
        server=server,
        client_loaders=loaders,
        client_optimizers=optimizers,
        server_optimizer=server_optimizer,
        criterion=nn.CrossEntropyLoss(),
        num_rounds=3,
        output_dir=tmp_path,
        probe_loaders=loaders,
        record_diagnostics=True,
        stop_after_round=1,
        stop_after_stage="round_start",
    )

    assert result["executed_rounds"] == 1

    assert result["completed_rounds"] == 0

    assert result["stopped_at_stage"] == "round_start"

    assert result["history"][0]["training"] is None

    trajectory = result["history"][0]["trajectory"]

    assert trajectory["server_update_norm"] == 0.0

    assert trajectory["server_update_similarity"] is None

    assert trajectory["post_to_next_pre_similarity"] is None


def make_convergence_setup():
    """构建一个不启用诊断的小型训练环境。"""

    from pathlib import Path

    project_root = Path(__file__).resolve().parents[1]

    config = load_config(
        project_root / "configs" / "test_cpu.yaml"
    )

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
        )
        for _ in clients
    ]

    return (
        clients,
        server,
        loaders,
        client_optimizers,
        server_optimizer,
    )


def test_experiment_runner_stops_on_convergence(tmp_path):

    torch.manual_seed(123)

    (
        clients,
        server,
        loaders,
        client_optimizers,
        server_optimizer,
    ) = make_convergence_setup()

    result = run_splitfed_experiment(
        clients=clients,
        server=server,
        client_loaders=loaders,
        client_optimizers=client_optimizers,
        server_optimizer=server_optimizer,
        criterion=nn.CrossEntropyLoss(),
        num_rounds=5,
        output_dir=tmp_path,
        record_diagnostics=False,
        max_batches_per_client=1,
        patience=1,
        min_delta=1e9,
    )

    assert result["converged"] is True

    # 第 1 轮建立最优损失，第 2 轮未改善即停止
    assert result["executed_rounds"] == 2

    assert result["stopped_at_round"] == 2

    assert result["rounds_without_improvement"] == 1


def test_experiment_runner_evaluates_global_test_set(tmp_path):

    torch.manual_seed(123)

    (
        clients,
        server,
        loaders,
        client_optimizers,
        server_optimizer,
    ) = make_convergence_setup()

    test_loader = make_loader(
        count=8,
        sequence_length=64,
        input_dim=16,
        num_classes=3,
    )

    result = run_splitfed_experiment(
        clients=clients,
        server=server,
        client_loaders=loaders,
        client_optimizers=client_optimizers,
        server_optimizer=server_optimizer,
        criterion=nn.CrossEntropyLoss(),
        num_rounds=2,
        output_dir=tmp_path,
        record_diagnostics=False,
        max_batches_per_client=1,
        stop_after_round=1,
        test_loader=test_loader,
    )

    assert result["evaluation"] is not None

    assert result["evaluation"]["num_examples"] == 8

    assert 0.0 <= result["evaluation"]["test_accuracy"] <= 1.0

    assert (
        result["history"][0]["evaluation"]
        is not None
    )


def test_experiment_runner_respects_min_rounds(tmp_path):

    torch.manual_seed(123)

    (
        clients,
        server,
        loaders,
        client_optimizers,
        server_optimizer,
    ) = make_convergence_setup()

    result = run_splitfed_experiment(
        clients=clients,
        server=server,
        client_loaders=loaders,
        client_optimizers=client_optimizers,
        server_optimizer=server_optimizer,
        criterion=nn.CrossEntropyLoss(),
        num_rounds=5,
        output_dir=tmp_path,
        record_diagnostics=False,
        max_batches_per_client=1,
        patience=1,
        min_delta=1e9,
        min_rounds=3,
    )

    assert result["converged"] is True

    assert result["executed_rounds"] == 3