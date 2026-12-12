from pathlib import Path

import torch

from utils.config import load_config

from experiments.core import run_single_experiment
from experiments.core.single_run import build_optimizer


def test_single_experiment(tmp_path):

    # =====================================
    # 1. 加载 CPU 训练配置
    # =====================================

    project_root = Path(__file__).resolve().parents[1]

    config = load_config(
        project_root / "configs" / "cpu_train.yaml"
    )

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


def test_optimizer_is_built_from_config():

    project_root = Path(__file__).resolve().parents[1]

    config = load_config(
        project_root / "configs" / "cpu_train.yaml"
    )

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