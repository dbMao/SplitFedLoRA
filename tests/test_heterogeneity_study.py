import csv
import json

import pytest

from experiments.run_heterogeneity import (
    run_heterogeneity_study,
)

from tests.helpers import make_toy_bundle, make_toy_config


def test_heterogeneity_study(tmp_path, monkeypatch):

    monkeypatch.setattr(
        "experiments.core.single_run.build_federated_datasets",
        lambda config: make_toy_bundle(config),
    )

    config = make_toy_config()

    # 本测试只运行一组非常小的实验
    output_root = tmp_path / "heterogeneity_test"

    result = run_heterogeneity_study(
        base_config=config,

        output_root=output_root,

        heterogeneity_levels=[0.3],

        seeds=[123],

        num_rounds=1,

        train_batch_size=64,

        probe_batch_size=32,

        client_lr=0.01,

        server_lr=0.01,

        device="cpu",

        record_diagnostics=True,

        save_raw_diagnostics=False,

        max_batches_per_client=1,
    )

    # 检查实验数量
    assert result["num_experiments"] == 1

    # 检查目录
    run_dir = (
        output_root
        / "alpha_0.3"
        / "seed_123"
    )

    assert run_dir.exists()

    # 检查单次实验的文件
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
            run_dir / filename
        ).exists()

    # 检查汇总 CSV
    summary_path = output_root / "study_summary.csv"

    assert summary_path.exists()

    with open(
        summary_path,
        "r",
        encoding="utf-8-sig",
    ) as file:

        rows = list(
            csv.DictReader(file)
        )

    assert len(rows) == 1

    assert float(rows[0]["heterogeneity"]) == 0.3

    # 检查研究配置
    with open(
        output_root / "study_metadata.json",
        "r",
        encoding="utf-8",
    ) as file:

        metadata = json.load(file)

    assert metadata["num_experiments"] == 1

    assert metadata["heterogeneity_levels"] == [0.3]

    assert metadata["seeds"] == [123]


def test_heterogeneity_study_rejects_invalid_alpha(tmp_path):

    config = {
        "data": {
            "num_clients": 2,
        }
    }

    with pytest.raises(ValueError):

        run_heterogeneity_study(
            base_config=config,

            output_root=tmp_path / "invalid",

            heterogeneity_levels=[1.5],

            seeds=[123],

            num_rounds=1,
        )


def test_heterogeneity_study_rejects_nonempty_output(tmp_path):

    output_root = tmp_path / "existing"

    output_root.mkdir()

    (output_root / "old.txt").write_text(
        "old experiment",
        encoding="utf-8",
    )

    with pytest.raises(FileExistsError):

        run_heterogeneity_study(
            base_config={},

            output_root=output_root,

            heterogeneity_levels=[0.5],

            seeds=[123],

            num_rounds=1,
        )