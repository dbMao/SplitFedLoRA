import csv
import copy
import json

from pathlib import Path

from utils.config import load_config

from experiments.core import run_single_experiment


# =========================================
# 1. 异构性实验设计
# =========================================

SEEDS = [
    123,
]

HETEROGENEITY_LEVELS = [
    0.0,
    0.2,
    0.4,
    0.6,
    0.8,
    1.0,
]

NUM_ROUNDS = 10

TRAIN_BATCH_SIZE = 16
PROBE_BATCH_SIZE = 16

DEVICE = "cpu"

RECORD_DIAGNOSTICS = True
SAVE_RAW_DIAGNOSTICS = False


# =========================================
# 2. 执行异构性实验
# =========================================

def run_heterogeneity_study(
    base_config,
    output_root,
    heterogeneity_levels,
    seeds,
    num_rounds,

    train_batch_size=16,
    probe_batch_size=16,

    client_lr=None,
    server_lr=None,

    device="cpu",

    record_diagnostics=True,
    save_raw_diagnostics=False,

    max_batches_per_client=None,
):
    """
    执行一组异构性对照实验。

    本函数只负责：

        1. 遍历异构强度。
        2. 遍历随机种子。
        3. 创建每组实验的配置和目录。
        4. 调用通用单次实验执行器。
        5. 汇总所有实验的结果。

    不负责模型创建、训练、聚合或机制诊断的具体实现。
    """

    # =====================================
    # 1. 检查参数
    # =====================================

    if not heterogeneity_levels:
        raise ValueError(
            "heterogeneity_levels cannot be empty."
        )

    if not seeds:
        raise ValueError(
            "seeds cannot be empty."
        )

    if num_rounds < 1:
        raise ValueError(
            "num_rounds must be >= 1."
        )

    for alpha in heterogeneity_levels:

        if not 0.0 <= alpha <= 1.0:
            raise ValueError(
                f"Invalid heterogeneity: {alpha}"
            )

    # =====================================
    # 2. 创建实验总目录
    # =====================================

    output_root = Path(output_root)

    if output_root.exists() and any(
        output_root.iterdir()
    ):
        raise FileExistsError(
            f"Output directory already contains files: "
            f"{output_root}"
        )

    output_root.mkdir(
        parents=True,
        exist_ok=True,
    )

    # =====================================
    # 2.5 解析学习率
    # =====================================

    # 未显式指定时，使用基础配置文件中的学习率
    default_lr = float(
        base_config["training"]["learning_rate"]
    )

    client_lr = (
        default_lr if client_lr is None else client_lr
    )

    server_lr = (
        default_lr if server_lr is None else server_lr
    )

    # =====================================
    # 3. 保存整个研究实验的配置
    # =====================================

    study_metadata = {
        "study": "heterogeneity",

        "heterogeneity_levels": [
        float(alpha) for alpha in heterogeneity_levels
    ],

    "seeds": [
        int(seed) for seed in seeds
    ],

    "num_rounds": int(num_rounds),

        "train_batch_size": train_batch_size,

        "probe_batch_size": probe_batch_size,

        "client_lr": client_lr,

        "server_lr": server_lr,

        "device": str(device),

        "record_diagnostics": record_diagnostics,

        "save_raw_diagnostics": save_raw_diagnostics,

        "num_experiments": (
            len(heterogeneity_levels) * len(seeds)
        ),
    }

    with open(
        output_root / "study_metadata.json",
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            study_metadata,
            file,
            indent=4,
            ensure_ascii=False,
        )

    # =====================================
    # 4. 循环执行实验
    # =====================================

    all_results = []

    experiment_index = 0

    total_experiments = (
        len(heterogeneity_levels) * len(seeds)
    )

    for alpha in heterogeneity_levels:

        for seed in seeds:

            experiment_index += 1

            print("\n" + "=" * 60)

            print(
                f"Experiment {experiment_index}/{total_experiments}"
            )

            print(
                f"Heterogeneity: {alpha}"
            )

            print(
                f"Seed: {seed}"
            )

            print("=" * 60)

            # -----------------------------
            # 创建独立实验配置
            # -----------------------------

            config = copy.deepcopy(
                base_config
            )

            config["data"]["heterogeneity"] = alpha

            # -----------------------------
            # 创建独立实验目录
            # -----------------------------

            run_dir = (
                output_root
                / f"alpha_{alpha:.1f}"
                / f"seed_{seed}"
            )

            # -----------------------------
            # 调用通用执行器
            # -----------------------------

            result = run_single_experiment(
                config=config,

                seed=seed,

                output_dir=run_dir,

                num_rounds=num_rounds,

                train_batch_size=train_batch_size,

                probe_batch_size=probe_batch_size,

                client_lr=client_lr,

                server_lr=server_lr,

                device=device,

                record_diagnostics=record_diagnostics,

                stop_after_round=num_rounds,

                stop_after_stage="post_aggregation",

                max_batches_per_client=max_batches_per_client,

                save_raw_diagnostics=save_raw_diagnostics,
            )

            summary = result["summary"]

            all_results.append(summary)

            print(
                f"Completed rounds: "
                f"{summary['completed_rounds']}"
            )

            print(
                f"Final mean loss: "
                f"{summary['final_mean_loss']}"
            )

    # =====================================
    # 5. 保存实验汇总 CSV
    # =====================================

    summary_path = (
        output_root / "pilot_summary.csv"
    )

    if all_results:

        with open(
            summary_path,
            "w",
            newline="",
            encoding="utf-8-sig",
        ) as file:

            fieldnames = list(
                all_results[0].keys()
            )

            writer = csv.DictWriter(
                file,
                fieldnames=fieldnames,
            )

            writer.writeheader()

            writer.writerows(
                all_results
            )

    # =====================================
    # 6. 返回整个研究实验结果
    # =====================================

    print("\n" + "=" * 60)

    print(
        "Heterogeneity study completed."
    )

    print("=" * 60)

    return {
        "num_experiments": len(all_results),

        "results": all_results,

        "summary_path": str(summary_path),

        "output_dir": str(output_root),
    }


# =========================================
# 3. 主入口
# =========================================

def main():

    project_root = Path(__file__).resolve().parents[1]

    # 基础实验配置
    config_path = (
        project_root
        / "configs"
        / "smoke_test.yaml"
    )

    base_config = load_config(
        config_path
    )

    # 所有异构性实验的统一输出目录
    output_root = (
        project_root
        / "outputs"
        / "heterogeneity_pilot"
    )

    result = run_heterogeneity_study(
        base_config=base_config,

        output_root=output_root,

        heterogeneity_levels=HETEROGENEITY_LEVELS,

        seeds=SEEDS,

        num_rounds=NUM_ROUNDS,

        train_batch_size=TRAIN_BATCH_SIZE,

        probe_batch_size=PROBE_BATCH_SIZE,

        device=DEVICE,

        record_diagnostics=RECORD_DIAGNOSTICS,

        save_raw_diagnostics=SAVE_RAW_DIAGNOSTICS,
    )

    print("\nExperiment summary:")

    print(
        f"Total experiments: {result['num_experiments']}"
    )

    print(
        f"Summary file: {result['summary_path']}"
    )


if __name__ == "__main__":
    main()