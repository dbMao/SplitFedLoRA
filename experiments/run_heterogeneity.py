import argparse
import csv
import copy
import json
import math
import shutil

from pathlib import Path

from utils.config import load_config
from utils.device import resolve_device

from experiments.core import run_single_experiment


# =========================================
# 1. 异构性实验默认设计
# =========================================

DEFAULT_SEEDS = [
    123,
    456,
    789,
    1011,
    1213,
]

DEFAULT_HETEROGENEITY_LEVELS = [
    0.0,
    0.2,
    0.4,
    0.6,
    0.8,
    1.0,
]

DEFAULT_PROBE_BATCH_SIZE = 16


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

    patience=None,
    min_delta=0.0,
    min_rounds=1,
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

    if patience is not None:

        if (
            isinstance(patience, bool)
            or not isinstance(patience, int)
            or patience < 1
        ):
            raise ValueError(
                "patience must be a positive integer or None."
            )

    if (
        isinstance(min_delta, bool)
        or not isinstance(min_delta, (int, float))
        or not math.isfinite(min_delta)
        or min_delta < 0
    ):
        raise ValueError(
            "min_delta must be a non-negative finite number."
        )

    if (
        isinstance(min_rounds, bool)
        or not isinstance(min_rounds, int)
        or min_rounds < 1
    ):
        raise ValueError(
            "min_rounds must be a positive integer."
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
    # 2.5 解析聚合间隔
    # =====================================

    aggregation_config = base_config.get(
        "aggregation",
        {},
    )

    aggregation_interval = aggregation_config.get(
        "interval",
        1,
    )

    if (
        isinstance(aggregation_interval, bool)
        or not isinstance(aggregation_interval, int)
        or aggregation_interval < 1
    ):

        raise ValueError(
            "aggregation.interval must be a positive integer."
        )

    # =====================================
    # 2.6 解析学习率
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

        "aggregation_interval": aggregation_interval,

        "train_batch_size": train_batch_size,

        "probe_batch_size": probe_batch_size,

        "client_lr": client_lr,

        "server_lr": server_lr,

        "device": str(device),

        "record_diagnostics": record_diagnostics,

        "save_raw_diagnostics": save_raw_diagnostics,

        "max_batches_per_client": max_batches_per_client,

        "patience": patience,

        "min_delta": min_delta,

        "min_rounds": min_rounds,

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

                patience=patience,

                min_delta=min_delta,

                min_rounds=min_rounds,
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

            print(
                f"Converged: "
                f"{summary['converged']}"
            )

            if summary.get("hit_max_rounds"):

                print(
                    "Warning: reached max rounds without "
                    "convergence. Increase training.rounds "
                    "or adjust patience/min_delta."
                )

    # =====================================
    # 5. 保存实验汇总 CSV
    # =====================================

    summary_path = (
        output_root / "study_summary.csv"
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

def main(argv=None):

    project_root = Path(__file__).resolve().parents[1]

    parser = argparse.ArgumentParser(
        description=(
            "Run a SplitFedLoRA heterogeneity study: "
            "config x seeds x heterogeneity levels."
        )
    )

    parser.add_argument(
        "--config",
        type=Path,
        default=project_root / "configs" / "cpu_train.yaml",
        help="基础实验配置（默认 configs/cpu_train.yaml）。",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help=(
            "输出根目录；默认读取 output.root "
            "并拼接 heterogeneity_study。"
        ),
    )

    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=None,
        help=(
            "随机种子列表；默认读取 experiment.seeds，"
            "未配置时使用内置 5 个种子。"
        ),
    )

    parser.add_argument(
        "--alphas",
        type=float,
        nargs="+",
        default=None,
        help=(
            "异构强度列表；默认读取 "
            "data.heterogeneity_levels，"
            "未配置时使用内置 6 档。"
        ),
    )

    parser.add_argument(
        "--rounds",
        type=int,
        default=None,
        help="训练轮数（默认读取 training.rounds）。",
    )

    parser.add_argument(
        "--interval",
        type=int,
        default=None,
        help=(
            "覆盖 aggregation.interval；不指定时读取配置文件。"
        ),
    )

    parser.add_argument(
        "--train-batch-size",
        type=int,
        default=None,
        help="训练 batch 大小（默认读取 training.batch_size）。",
    )

    parser.add_argument(
        "--probe-batch-size",
        type=int,
        default=None,
        help=(
            "诊断 Probe batch 大小；默认读取 "
            "diagnostics.probe_batch_size，未配置时为 16。"
        ),
    )

    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="cpu / cuda / auto（默认读取 runtime.device）。",
    )

    parser.add_argument(
        "--client-lr",
        type=float,
        default=None,
        help="客户端学习率（默认读取 training.learning_rate）。",
    )

    parser.add_argument(
        "--server-lr",
        type=float,
        default=None,
        help="服务器学习率（默认读取 training.learning_rate）。",
    )

    parser.add_argument(
        "--max-batches-per-client",
        type=int,
        default=None,
        help=(
            "每个客户端每轮最多训练的 batch 数；"
            "默认读取 training.max_batches_per_client。"
        ),
    )

    parser.add_argument(
        "--patience",
        type=int,
        default=None,
        help=(
            "连续多少轮没有有效改善后提前停止；"
            "默认读取 training.patience。"
        ),
    )

    parser.add_argument(
        "--min-delta",
        type=float,
        default=None,
        help=(
            "判定为有效改善所需的最小损失下降量；"
            "默认读取 training.min_delta。"
        ),
    )

    parser.add_argument(
        "--min-rounds",
        type=int,
        default=None,
        help=(
            "允许早停前至少完成的轮数；"
            "默认读取 training.min_rounds。"
        ),
    )

    save_raw_group = parser.add_mutually_exclusive_group()

    save_raw_group.add_argument(
        "--save-raw-diagnostics",
        dest="save_raw_diagnostics",
        action="store_true",
        default=None,
        help="保存每轮原始诊断 Tensor。",
    )

    save_raw_group.add_argument(
        "--no-save-raw-diagnostics",
        dest="save_raw_diagnostics",
        action="store_false",
        default=None,
        help="不保存原始诊断 Tensor。",
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="输出目录已存在时先删除再运行。",
    )

    args = parser.parse_args(argv)

    # =====================================
    # 1. 加载配置并解析参数
    # =====================================

    base_config = load_config(args.config)

    if args.interval is not None:

        if args.interval < 1:
            parser.error("--interval must be >= 1.")

        base_config.setdefault(
            "aggregation",
            {},
        )["interval"] = args.interval

    aggregation_interval = base_config.get(
        "aggregation",
        {},
    ).get("interval", 1)

    num_rounds = (
        args.rounds
        if args.rounds is not None
        else base_config["training"]["rounds"]
    )

    train_batch_size = (
        args.train_batch_size
        if args.train_batch_size is not None
        else base_config["training"]["batch_size"]
    )

    seeds = (
        args.seeds
        if args.seeds is not None
        else (
            base_config["experiment"].get("seeds")
            or DEFAULT_SEEDS
        )
    )

    alphas = (
        args.alphas
        if args.alphas is not None
        else (
            base_config["data"].get(
                "heterogeneity_levels"
            )
            or DEFAULT_HETEROGENEITY_LEVELS
        )
    )

    probe_batch_size = (
        args.probe_batch_size
        if args.probe_batch_size is not None
        else base_config["diagnostics"].get(
            "probe_batch_size",
            DEFAULT_PROBE_BATCH_SIZE,
        )
    )

    max_batches_per_client = (
        args.max_batches_per_client
        if args.max_batches_per_client is not None
        else base_config["training"].get(
            "max_batches_per_client"
        )
    )

    record_diagnostics = base_config["diagnostics"]["enabled"]

    training_config = base_config["training"]

    patience = (
        args.patience
        if args.patience is not None
        else training_config.get("patience")
    )

    config_min_delta = training_config.get("min_delta")

    min_delta = (
        args.min_delta
        if args.min_delta is not None
        else (
            config_min_delta
            if config_min_delta is not None
            else 0.0
        )
    )

    config_min_rounds = training_config.get(
        "min_rounds"
    )

    min_rounds = (
        args.min_rounds
        if args.min_rounds is not None
        else (
            config_min_rounds
            if config_min_rounds is not None
            else 1
        )
    )

    save_raw_diagnostics = (
        args.save_raw_diagnostics
        if args.save_raw_diagnostics is not None
        else base_config["diagnostics"].get(
            "save_raw",
            False,
        )
    )

    if args.device is not None:

        device_config = copy.deepcopy(base_config)

        device_config["runtime"]["device"] = args.device

        device = resolve_device(device_config)

    else:

        device = resolve_device(base_config)

    if args.output is not None:

        output_root = args.output

    else:

        output_root_config = Path(
            base_config["output"]["root"]
        )

        if not output_root_config.is_absolute():
            output_root_config = (
                project_root / output_root_config
            )

        study_dir_name = f"I={aggregation_interval}"

        output_root = (
            output_root_config / study_dir_name
        )

    if (
        args.overwrite
        and output_root.exists()
    ):
        shutil.rmtree(output_root)

    # =====================================
    # 2. 打印本次实验计划
    # =====================================

    print("=" * 60)
    print("SplitFedLoRA heterogeneity study")
    print(f"Config      : {args.config}")
    print(f"Output      : {output_root}")
    print(f"Aggregation : every {aggregation_interval} round(s)")
    print(f"Seeds       : {seeds}")
    print(f"Alphas      : {alphas}")
    print(f"Rounds      : {num_rounds}")
    print(f"Train batch : {train_batch_size}")
    print(f"Probe batch : {probe_batch_size}")
    print(
        f"Max batches : "
        f"{max_batches_per_client if max_batches_per_client is not None else 'unlimited'}"
    )
    print(f"Diagnostics : {record_diagnostics}")
    print(f"Device      : {device}")
    print(
        f"Patience    : "
        f"{patience if patience is not None else 'disabled'}"
    )
    print(f"Min delta   : {min_delta}")
    print(f"Min rounds  : {min_rounds}")
    print(f"Save raw    : {save_raw_diagnostics}")
    print(
        f"Experiments : "
        f"{len(seeds) * len(alphas)}"
    )
    print("=" * 60)

    result = run_heterogeneity_study(
        base_config=base_config,

        output_root=output_root,

        heterogeneity_levels=alphas,

        seeds=seeds,

        num_rounds=num_rounds,

        train_batch_size=train_batch_size,

        probe_batch_size=probe_batch_size,

        client_lr=args.client_lr,

        server_lr=args.server_lr,

        device=device,

        record_diagnostics=record_diagnostics,

        save_raw_diagnostics=save_raw_diagnostics,

        max_batches_per_client=max_batches_per_client,

        patience=patience,

        min_delta=min_delta,

        min_rounds=min_rounds,
    )

    print("\nExperiment summary:")

    print(
        f"Total experiments: {result['num_experiments']}"
    )

    print(
        f"Summary file: {result['summary_path']}"
    )

    return output_root


if __name__ == "__main__":
    main()