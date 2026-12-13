import torch

from experiments.core import run_single_experiment
from experiments.core.single_run import build_optimizer

from tests.helpers import make_toy_bundle, make_toy_config


def test_single_experiment(tmp_path, monkeypatch):

    # =====================================
    # 1. 使用 toy 数据，避免下载 CIFAR
    # =====================================

    monkeypatch.setattr(
        "experiments.core.single_run.build_federated_datasets",
        lambda config: make_toy_bundle(config),
    )

    config = make_toy_config()

    # =====================================
    # 2. 创建一次小规模实验
    # =====================================

    output_dir = tmp_path / "single_run"

    result = run_single_experiment(
        config=config,

        seed=123,

        output_dir=output_dir,

        num_rounds=1,

        train_batch_size=16,

        probe_batch_size=16,

        client_lr=0.01,

        server_lr=0.01,

        device="cpu",

        record_diagnostics=True,

        stop_after_round=1,

        stop_after_stage="post_aggregation",

        # 只执行一个训练 Batch，缩短单元测试时间
        max_batches_per_client=1,

        save_raw_diagnostics=False,
    )

    # =====================================
    # 3. 检查返回结果
    # =====================================

    summary = result["summary"]

    assert summary["seed"] == 123

    assert summary["executed_rounds"] == 1

    assert summary["completed_rounds"] == 1

    assert summary["max_rounds"] == 1

    # 未启用早停且跑满上限：标记为 hit_max_rounds
    assert summary["converged"] is False
    assert summary["hit_max_rounds"] is True

    assert summary["final_mean_loss"] is not None

    assert torch.isfinite(
        torch.tensor(summary["final_mean_loss"])
    )

    # =====================================
    # 4. 检查生成的文件
    # =====================================

    expected_files = [
        "config.yaml",
        "metadata.json",
        "initial_model_state.pt",
        "final_checkpoint.pt",
        "metrics.csv",
        "diagnostics.jsonl",
        "run_summary.json",
    ]

    for filename in expected_files:

        assert (
            output_dir / filename
        ).exists()

    # =====================================
    # 5. 检查重复使用目录时拒绝覆盖
    # =====================================

    import pytest

    with pytest.raises(FileExistsError):

        run_single_experiment(
            config=config,
            seed=123,
            output_dir=output_dir,
            num_rounds=1,
        )


def test_single_experiment_reports_convergence(
    tmp_path,
    monkeypatch,
):

    monkeypatch.setattr(
        "experiments.core.single_run.build_federated_datasets",
        lambda config: make_toy_bundle(config),
    )

    config = make_toy_config()

    output_dir = tmp_path / "convergence"

    result = run_single_experiment(
        config=config,
        seed=123,
        output_dir=output_dir,
        num_rounds=5,
        train_batch_size=16,
        probe_batch_size=16,
        client_lr=0.01,
        server_lr=0.01,
        device="cpu",
        record_diagnostics=False,
        stop_after_round=5,
        stop_after_stage="post_aggregation",
        max_batches_per_client=1,
        patience=1,
        min_delta=1e9,
        min_rounds=1,
    )

    summary = result["summary"]

    assert summary["converged"] is True
    assert summary["max_rounds"] == 5
    assert summary["hit_max_rounds"] is False
    assert summary["executed_rounds"] == 2


def test_optimizer_is_built_from_config():

    config = make_toy_config()

    training = config["training"]

    parameter = torch.nn.Parameter(
        torch.zeros(2)
    )

    optimizer = build_optimizer(
        [parameter],
        optimizer_name=training["optimizer"],
        learning_rate=training["learning_rate"],
        weight_decay=training["weight_decay"],
        betas=training.get("betas"),
    )

    assert isinstance(optimizer, torch.optim.SGD)

    assert optimizer.defaults["lr"] == 0.01

    assert (
        optimizer.defaults["weight_decay"]
        == training["weight_decay"]
    )