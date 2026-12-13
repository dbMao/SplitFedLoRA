import argparse
import csv
import json
import math
import re

from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev


# ============================================================
# 1. 常量定义
# ============================================================

PHASES = [
    "round_start",
    "pre_aggregation",
    "post_aggregation",
]

METRICS = [
    "mean_distance",
    "covariance_distance",
    "gradient_cosine",
    "gradient_norm",
    "gradient_consistency_error",
]

MIXTURE_METRICS = [
    "mixture_mean_shift",
    "mixture_variance_shift",
    "mixture_covariance_shift",
    "mixture_mean_relative_shift",
    "mixture_variance_relative_shift",
    "mixture_covariance_relative_shift",
]

CHANGE_METRIC_KEYS = [
    "mean_shift",
    "variance_shift",
    "covariance_shift",
    "gradient_shift",
    "gradient_direction_similarity",
    "gradient_norm_change",
    "gradient_cosine_change",
    "pairwise_mean_distance_change",
    "pairwise_covariance_distance_change",
    *MIXTURE_METRICS,
]

LOCAL_COMPARISON_FIELDS = [
    f"local_{key}"
    for key in CHANGE_METRIC_KEYS
]

AGGREGATION_COMPARISON_FIELDS = [
    f"aggregation_{key}"
    for key in CHANGE_METRIC_KEYS
]

RATIO_FIELDS = [
    "mean_shift_ratio",
    "covariance_shift_ratio",
    "mixture_mean_shift_ratio",
    "mixture_covariance_shift_ratio",
]

COMPARISON_METRICS = [
    "local_mean_shift",
    "local_covariance_shift",
    "local_mixture_mean_shift",
    "local_mixture_covariance_shift",
    "local_mixture_mean_relative_shift",
    "local_mixture_covariance_relative_shift",
    "aggregation_mean_shift",
    "aggregation_covariance_shift",
    "aggregation_mixture_mean_shift",
    "aggregation_mixture_covariance_shift",
    "aggregation_mixture_mean_relative_shift",
    "aggregation_mixture_covariance_relative_shift",
    *RATIO_FIELDS,
]


# ============================================================
# 2. 基础数据检查
# ============================================================

def validate_number(value, context):
    """检查数值是否合法。"""

    try:
        value = float(value)
    except (TypeError, ValueError):
        raise ValueError(
            f"非法数值：{context}, value={value}"
        )

    if not math.isfinite(value):
        raise ValueError(
            f"出现 NaN 或 Infinity：{context}, value={value}"
        )

    return value


def calculate_mean(values, context):
    """计算非空、有限数值列表的均值。"""

    if not values:
        raise ValueError(
            f"无法计算空列表的均值：{context}"
        )

    values = [
        validate_number(value, context)
        for value in values
    ]

    return mean(values)


def matrix_off_diagonal_mean(matrix, context):
    """
    计算矩阵非对角线元素的均值。

    要求至少有两个客户端。
    """

    if not isinstance(matrix, list):
        raise ValueError(
            f"矩阵格式错误：{context}"
        )

    num_clients = len(matrix)

    if num_clients < 2:
        raise ValueError(
            f"至少需要两个客户端：{context}"
        )

    for row in matrix:
        if not isinstance(row, list):
            raise ValueError(
                f"矩阵行格式错误：{context}"
            )

        if len(row) != num_clients:
            raise ValueError(
                f"矩阵不是方阵：{context}"
            )

    values = []

    for i, row in enumerate(matrix):
        for j, value in enumerate(row):

            if i != j:
                values.append(
                    validate_number(value, context)
                )

    return mean(values)


# ============================================================
# 3. 诊断指标提取
# ============================================================

def extract_phase_metrics(phase_data, context):
    """从一个诊断阶段提取标量指标。"""

    if not isinstance(phase_data, dict):
        raise ValueError(
            f"诊断阶段数据格式错误：{context}"
        )

    if "representation" not in phase_data:
        raise ValueError(
            f"缺少 representation：{context}"
        )

    if "gradient" not in phase_data:
        raise ValueError(
            f"缺少 gradient：{context}"
        )

    representation = phase_data["representation"]
    gradient = phase_data["gradient"]

    return {
        "mean_distance": matrix_off_diagonal_mean(
            representation["mean_l2_distance"],
            context,
        ),

        "covariance_distance": matrix_off_diagonal_mean(
            representation["covariance_frobenius_distance"],
            context,
        ),

        "gradient_cosine": matrix_off_diagonal_mean(
            gradient["cosine_similarity"],
            context,
        ),

        "gradient_norm": calculate_mean(
            gradient["gradient_norms"],
            context,
        ),

        "gradient_consistency_error": validate_number(
            gradient["gradient_consistency_error"],
            context,
        ),
    }


def extract_change_metrics(change_data, context):
    """提取本地训练或客户端聚合造成的变化。"""

    if not isinstance(change_data, dict):
        raise ValueError(
            f"变化诊断数据格式错误：{context}"
        )

    metrics = {
        "mean_shift": calculate_mean(
            change_data["mean_shift"],
            context,
        ),

        "variance_shift": calculate_mean(
            change_data["variance_shift"],
            context,
        ),

        "covariance_shift": calculate_mean(
            change_data["covariance_shift"],
            context,
        ),

        "gradient_shift": calculate_mean(
            change_data["gradient_shift"],
            context,
        ),

        "gradient_direction_similarity": calculate_mean(
            change_data["gradient_direction_similarity"],
            context,
        ),

        "gradient_norm_change": calculate_mean(
            change_data["gradient_norm_change"],
            context,
        ),

        "gradient_cosine_change": matrix_off_diagonal_mean(
            change_data["gradient_cosine_change"],
            context,
        ),

        "pairwise_mean_distance_change": matrix_off_diagonal_mean(
            change_data["pairwise_mean_distance_change"],
            context,
        ),

        "pairwise_covariance_distance_change": matrix_off_diagonal_mean(
            change_data["pairwise_covariance_distance_change"],
            context,
        ),
    }

    # 混合分布指标是后加的；旧实验没有这些字段。
    for key in MIXTURE_METRICS:

        value = change_data.get(key)

        metrics[key] = (
            None
            if value is None
            else validate_number(value, context)
        )

    return metrics


def empty_change_metrics():
    """用于缺失 local_training_change 的旧实验。"""

    return {
        key: None
        for key in CHANGE_METRIC_KEYS
    }


def safe_ratio(numerator, denominator):
    """计算比值；缺失或分母接近 0 时返回 None。"""

    if numerator is None or denominator is None:
        return None

    if abs(denominator) <= 1e-12:
        return None

    return numerator / denominator


# ============================================================
# 4. 读取和检查实验元数据
# ============================================================

def load_study_metadata(input_root):
    """读取实验预期配置。"""

    metadata_path = input_root / "study_metadata.json"

    if not metadata_path.exists():
        raise FileNotFoundError(
            f"缺少实验元数据：{metadata_path}"
        )

    with metadata_path.open("r", encoding="utf-8") as f:
        metadata = json.load(f)

    required_keys = {
        "heterogeneity_levels",
        "seeds",
        "num_rounds",
    }

    missing_keys = required_keys - metadata.keys()

    if missing_keys:
        raise ValueError(
            f"study_metadata.json 缺少字段：{missing_keys}"
        )

    alphas = [
        float(value)
        for value in metadata["heterogeneity_levels"]
    ]

    seeds = [
        int(value)
        for value in metadata["seeds"]
    ]

    num_rounds = int(metadata["num_rounds"])

    aggregation_interval = metadata.get(
        "aggregation_interval",
        1,
    )

    if (
        type(aggregation_interval) is not int
        or aggregation_interval < 1
    ):
        raise ValueError(
            "study_metadata.json 中的 aggregation_interval "
            "必须为正整数。"
        )

    # 启用收敛早停时，实验可能不会跑满 num_rounds
    early_stopping = metadata.get("patience") is not None

    if not alphas or not seeds:
        raise ValueError(
            "异构程度列表和随机种子列表不能为空。"
        )

    if len(set(alphas)) != len(alphas):
        raise ValueError(
            "heterogeneity_levels 中存在重复值。"
        )

    if len(set(seeds)) != len(seeds):
        raise ValueError(
            "seeds 中存在重复值。"
        )

    if num_rounds < 1:
        raise ValueError(
            "num_rounds 必须大于等于 1。"
        )

    return (
        sorted(alphas),
        sorted(seeds),
        num_rounds,
        early_stopping,
        aggregation_interval,
    )


# ============================================================
# 5. 检查实验目录是否完整
# ============================================================

def parse_run_directory(run_dir):
    """从目录名解析 alpha 和 seed。"""

    alpha_match = re.fullmatch(
        r"alpha_([-+]?\d*\.?\d+)",
        run_dir.parent.name,
    )

    seed_match = re.fullmatch(
        r"seed_(\d+)",
        run_dir.name,
    )

    if not alpha_match or not seed_match:
        raise ValueError(
            f"无法解析实验目录：{run_dir}"
        )

    alpha = float(alpha_match.group(1))
    seed = int(seed_match.group(1))

    return alpha, seed


def discover_experiments(input_root, expected_alphas, expected_seeds):
    """检查实际实验目录与预期实验是否一致。"""

    run_dirs = sorted(
        path
        for path in input_root.glob("alpha_*/seed_*")
        if path.is_dir()
    )

    actual_runs = {}

    for run_dir in run_dirs:

        alpha, seed = parse_run_directory(run_dir)

        key = (
            round(alpha, 8),
            seed,
        )

        if key in actual_runs:
            raise ValueError(
                f"发现重复实验目录：{run_dir}"
            )

        diagnostic_file = run_dir / "diagnostics.jsonl"

        if not diagnostic_file.exists():
            raise FileNotFoundError(
                f"实验目录缺少 diagnostics.jsonl：{run_dir}"
            )

        actual_runs[key] = diagnostic_file

    expected_runs = {
        (
            round(alpha, 8),
            seed,
        )
        for alpha in expected_alphas
        for seed in expected_seeds
    }

    actual_run_keys = set(actual_runs.keys())

    missing_runs = expected_runs - actual_run_keys
    unexpected_runs = actual_run_keys - expected_runs

    if missing_runs or unexpected_runs:

        raise ValueError(
            "\n实验目录不完整。\n"
            f"缺失实验：{sorted(missing_runs)}\n"
            f"意外实验：{sorted(unexpected_runs)}"
        )

    return actual_runs


# ============================================================
# 6. 读取单个实验的 JSONL
# ============================================================

def read_single_experiment(
    file_path,
    alpha,
    seed,
    num_rounds,
    allow_missing_rounds=False,
):
    """
    读取一个 seed 的实验记录。

    allow_missing_rounds=True 时允许早停导致缺少末尾轮次，
    但仍要求已记录的轮次从 1 开始连续。
    """

    per_seed_rows = []
    aggregation_rows = []
    round_change_rows = []
    training_rows = []

    seen_rounds = set()

    with file_path.open("r", encoding="utf-8") as f:

        for line_number, line in enumerate(f, start=1):

            if not line.strip():
                continue

            context = (
                f"file={file_path}, "
                f"line={line_number}"
            )

            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"JSON 格式错误：{context}"
                ) from exc

            if record.get("completed") is not True:
                raise ValueError(
                    f"发现未完成的 Round：{context}"
                )

            round_id = int(record["round"])

            if not 1 <= round_id <= num_rounds:
                raise ValueError(
                    f"Round 超出预期范围：{context}, "
                    f"round={round_id}"
                )

            if round_id in seen_rounds:
                raise ValueError(
                    f"发现重复 Round：{context}, "
                    f"round={round_id}"
                )

            seen_rounds.add(round_id)

            # ----------------------------------------
            # 训练损失
            # ----------------------------------------

            training = record.get("training")

            if not isinstance(training, dict):
                raise ValueError(
                    f"缺少有效的 training 数据：{context}"
                )

            training_loss = validate_number(
                training["mean_loss"],
                context,
            )

            evaluation = record.get("evaluation") or {}

            training_rows.append({
                "alpha": alpha,
                "seed": seed,
                "round": round_id,
                "mean_loss": training_loss,
                "test_loss": evaluation.get("test_loss"),
                "test_accuracy": evaluation.get(
                    "test_accuracy"
                ),
            })

            # ----------------------------------------
            # 三个诊断阶段
            # ----------------------------------------

            diagnostics = record.get("diagnostics")

            if not isinstance(diagnostics, dict):
                raise ValueError(
                    f"缺少 diagnostics：{context}"
                )

            for phase in PHASES:

                if phase not in diagnostics:
                    raise ValueError(
                        f"缺少诊断阶段 {phase}：{context}"
                    )

                metrics = extract_phase_metrics(
                    diagnostics[phase],
                    context,
                )

                per_seed_rows.append({
                    "alpha": alpha,
                    "seed": seed,
                    "round": round_id,
                    "phase": phase,
                    **metrics,
                })

            # ----------------------------------------
            # 聚合影响
            # ----------------------------------------

            aggregated = diagnostics.get(
                "aggregated",
                True,
            )

            if not isinstance(aggregated, bool):
                raise ValueError(
                    f"aggregated 必须为布尔值：{context}"
                )

            if "aggregation_change" not in diagnostics:
                raise ValueError(
                    f"缺少 aggregation_change：{context}"
                )

            changes = extract_change_metrics(
                diagnostics["aggregation_change"],
                context,
            )

            local_change_data = diagnostics.get(
                "local_training_change"
            )

            if isinstance(local_change_data, dict):

                local_changes = extract_change_metrics(
                    local_change_data,
                    context,
                )

            else:

                local_changes = empty_change_metrics()

            trajectory = record.get("trajectory") or {}

            previous_aggregated = trajectory.get(
                "previous_aggregated"
            )

            if previous_aggregated not in (None, True, False):
                raise ValueError(
                    f"previous_aggregated 必须为布尔值或 null："
                    f"{context}"
                )

            local_comparison = {
                f"local_{key}": value
                for key, value in local_changes.items()
            }

            if aggregated:

                aggregation_comparison = {
                    f"aggregation_{key}": value
                    for key, value in changes.items()
                }

            else:

                # 非聚合轮没有聚合漂移，留空而不是写 0。
                aggregation_comparison = {
                    f"aggregation_{key}": None
                    for key in changes
                }

            comparison_row = {
                "alpha": alpha,
                "seed": seed,
                "round": round_id,
                "aggregated": aggregated,
                "previous_aggregated": previous_aggregated,
                **local_comparison,
                **aggregation_comparison,
            }

            for field in (
                "mean_shift",
                "covariance_shift",
                "mixture_mean_shift",
                "mixture_covariance_shift",
            ):

                comparison_row[f"{field}_ratio"] = safe_ratio(
                    comparison_row.get(
                        f"aggregation_{field}"
                    ),
                    comparison_row.get(
                        f"local_{field}"
                    ),
                )

            round_change_rows.append(comparison_row)

            aggregation_rows.append({
                "alpha": alpha,
                "seed": seed,
                "round": round_id,
                "aggregated": aggregated,
                **changes,

                "server_update_norm": trajectory.get(
                    "server_update_norm"
                ),

                "server_update_similarity": trajectory.get(
                    "server_update_similarity"
                ),

                "post_to_next_pre_similarity": (
                    trajectory.get(
                        "post_to_next_pre_similarity"
                    )
                ),
            })

    if not seen_rounds:
        raise ValueError(
            f"实验不包含任何 Round：{file_path}"
        )

    if allow_missing_rounds:

        # 只允许缺少末尾轮次，不允许中间出现空洞
        expected_rounds = set(
            range(1, max(seen_rounds) + 1)
        )

    else:

        expected_rounds = set(
            range(1, num_rounds + 1)
        )

    missing_rounds = expected_rounds - seen_rounds

    if missing_rounds:
        raise ValueError(
            f"实验缺少 Round：{file_path}, "
            f"missing={sorted(missing_rounds)}"
        )

    return (
        per_seed_rows,
        aggregation_rows,
        round_change_rows,
        training_rows,
    )


# ============================================================
# 7. 跨 Seed 统计
# ============================================================

def aggregate_metrics(
    rows,
    expected_seeds,
    strict_seeds=True,
):
    """
    按照 alpha、round、phase 对不同 seed 进行统计。

    strict_seeds=False 时允许某些 seed 因早停缺少后续轮次。
    """

    grouped = defaultdict(list)

    for row in rows:

        key = (
            row["alpha"],
            row["round"],
            row["phase"],
        )

        grouped[key].append(row)

    results = []

    for key, group in sorted(grouped.items()):

        alpha, round_id, phase = key

        actual_seeds = {
            row["seed"]
            for row in group
        }

        if (
            strict_seeds
            and actual_seeds != set(expected_seeds)
        ):
            raise ValueError(
                f"统计分组缺少 Seed："
                f"alpha={alpha}, round={round_id}, "
                f"phase={phase}"
            )

        result = {
            "alpha": alpha,
            "round": round_id,
            "phase": phase,
            "num_seeds": len(group),
        }

        for metric in METRICS:

            values = [
                float(row[metric])
                for row in group
            ]

            result[f"{metric}_mean"] = mean(values)

            result[f"{metric}_std"] = (
                stdev(values)
                if len(values) > 1
                else 0.0
            )

        results.append(result)

    return results


def aggregate_training_metrics(
    rows,
    expected_seeds,
    strict_seeds=True,
):
    """
    按照 alpha、round 对不同 seed 的训练损失进行统计。

    strict_seeds=False 时允许某些 seed 因早停缺少后续轮次。
    """

    grouped = defaultdict(list)

    for row in rows:

        key = (
            row["alpha"],
            row["round"],
        )

        grouped[key].append(row)

    results = []

    for key, group in sorted(grouped.items()):

        alpha, round_id = key

        actual_seeds = {
            row["seed"]
            for row in group
        }

        if (
            strict_seeds
            and actual_seeds != set(expected_seeds)
        ):
            raise ValueError(
                f"训练统计缺少 Seed："
                f"alpha={alpha}, round={round_id}"
            )

        values = [
            float(row["mean_loss"])
            for row in group
        ]

        result = {
            "alpha": alpha,
            "round": round_id,
            "num_seeds": len(values),
            "mean_loss_mean": mean(values),
            "mean_loss_std": (
                stdev(values)
                if len(values) > 1
                else 0.0
            ),
        }

        for metric in ("test_loss", "test_accuracy"):

            metric_values = [
                float(row[metric])
                for row in group
                if row.get(metric) not in (None, "")
            ]

            if metric_values:

                result[f"{metric}_mean"] = mean(
                    metric_values
                )

                result[f"{metric}_std"] = (
                    stdev(metric_values)
                    if len(metric_values) > 1
                    else 0.0
                )

            else:

                result[f"{metric}_mean"] = None
                result[f"{metric}_std"] = None

        results.append(result)

    return results


def aggregate_change_comparison(
    rows,
    expected_seeds,
    strict_seeds=True,
):
    """
    按 alpha 和 aggregated 聚合“本地训练 vs 聚合边界”的表示变化。

    非聚合轮的 aggregation_* 指标为空，因此只统计 local_*；
    这样不会把“没有聚合”误当成“聚合漂移为 0”。
    """

    grouped = defaultdict(list)

    for row in rows:

        key = (
            row["alpha"],
            row["aggregated"],
        )

        grouped[key].append(row)

    results = []

    for key, group in sorted(grouped.items()):

        alpha, aggregated = key

        actual_seeds = {
            row["seed"]
            for row in group
        }

        if (
            strict_seeds
            and actual_seeds != set(expected_seeds)
        ):
            raise ValueError(
                f"变化对比统计缺少 Seed："
                f"alpha={alpha}, aggregated={aggregated}"
            )

        result = {
            "alpha": alpha,
            "aggregated": aggregated,
            "num_seeds": len(actual_seeds),
            "num_rounds": len(group),
        }

        for metric in COMPARISON_METRICS:

            values = [
                float(row[metric])
                for row in group
                if row.get(metric) not in (None, "")
            ]

            if values:

                result[f"{metric}_mean"] = mean(values)
                result[f"{metric}_std"] = (
                    stdev(values)
                    if len(values) > 1
                    else 0.0
                )

            else:

                result[f"{metric}_mean"] = None
                result[f"{metric}_std"] = None

        results.append(result)

    return results


# ============================================================
# 8. CSV 和报告保存
# ============================================================

def write_csv(path, rows, fieldnames):

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with path.open(
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames,
        )

        writer.writeheader()
        writer.writerows(rows)


def save_summary_report(
    summary_dir,
    expected_alphas,
    expected_seeds,
    num_rounds,
    early_stopping,
    aggregation_interval,
    per_seed_rows,
    aggregated_rows,
    aggregation_rows,
    round_change_rows,
    change_comparison_rows,
):
    """保存汇总过程的基本信息。"""

    report = {
        "heterogeneity_levels": expected_alphas,
        "seeds": expected_seeds,
        "num_rounds": num_rounds,
        "early_stopping": early_stopping,
        "aggregation_interval": aggregation_interval,

        "num_experiments": (
            len(expected_alphas) * len(expected_seeds)
        ),

        "num_per_seed_records": len(per_seed_rows),

        "num_aggregated_records": len(aggregated_rows),

        "num_aggregation_records": len(aggregation_rows),

        "num_round_change_records": len(round_change_rows),

        "num_change_comparison_records": len(
            change_comparison_rows
        ),

        "status": "completed",
    }

    report_path = summary_dir / "summary_report.json"

    with report_path.open("w", encoding="utf-8") as f:
        json.dump(
            report,
            f,
            ensure_ascii=False,
            indent=4,
        )


# ============================================================
# 9. 主汇总流程
# ============================================================

def summarize_study(input_root):

    input_root = Path(input_root)

    if not input_root.exists():
        raise FileNotFoundError(
            f"实验目录不存在：{input_root}"
        )

    # ----------------------------------------
    # 读取实验预期配置
    # ----------------------------------------

    (
        expected_alphas,
        expected_seeds,
        num_rounds,
        early_stopping,
        aggregation_interval,
    ) = load_study_metadata(input_root)

    print("=" * 60)
    print("Starting heterogeneity study summarization.")
    print(f"Alpha levels : {expected_alphas}")
    print(f"Seeds        : {expected_seeds}")
    print(f"Rounds       : {num_rounds}")
    print(f"Early stop   : {early_stopping}")
    print(f"Aggregation  : every {aggregation_interval} round(s)")
    print("=" * 60)

    # ----------------------------------------
    # 检查实验目录
    # ----------------------------------------

    experiment_files = discover_experiments(
        input_root,
        expected_alphas,
        expected_seeds,
    )

    print(
        f"Experiment directories validated: "
        f"{len(experiment_files)}"
    )

    # ----------------------------------------
    # 读取全部实验记录
    # ----------------------------------------

    per_seed_rows = []
    aggregation_rows = []
    round_change_rows = []
    training_rows = []

    for (alpha, seed), file_path in sorted(
        experiment_files.items()
    ):

        print(
            f"Reading alpha={alpha:.2f}, seed={seed}"
        )

        result = read_single_experiment(
            file_path=file_path,
            alpha=alpha,
            seed=seed,
            num_rounds=num_rounds,
            allow_missing_rounds=early_stopping,
        )

        (
            per_seed,
            aggregation,
            round_changes,
            training,
        ) = result

        per_seed_rows.extend(per_seed)
        aggregation_rows.extend(aggregation)
        round_change_rows.extend(round_changes)
        training_rows.extend(training)

    # ----------------------------------------
    # 跨 Seed 统计
    # ----------------------------------------

    aggregated_rows = aggregate_metrics(
        per_seed_rows,
        expected_seeds,
        strict_seeds=not early_stopping,
    )

    aggregated_training_rows = aggregate_training_metrics(
        training_rows,
        expected_seeds,
        strict_seeds=not early_stopping,
    )

    change_comparison_rows = aggregate_change_comparison(
        round_change_rows,
        expected_seeds,
        strict_seeds=not early_stopping,
    )

    # ----------------------------------------
    # 排序，方便阅读
    # ----------------------------------------

    per_seed_rows.sort(
        key=lambda row: (
            row["alpha"],
            row["seed"],
            row["round"],
            row["phase"],
        )
    )

    aggregation_rows.sort(
        key=lambda row: (
            row["alpha"],
            row["seed"],
            row["round"],
        )
    )

    round_change_rows.sort(
        key=lambda row: (
            row["alpha"],
            row["seed"],
            row["round"],
        )
    )

    training_rows.sort(
        key=lambda row: (
            row["alpha"],
            row["seed"],
            row["round"],
        )
    )

    # ----------------------------------------
    # 保存 CSV
    # ----------------------------------------

    summary_dir = input_root / "summary"

    write_csv(
        summary_dir / "per_seed_metrics.csv",
        per_seed_rows,
        [
            "alpha",
            "seed",
            "round",
            "phase",
            *METRICS,
        ],
    )

    write_csv(
        summary_dir / "aggregated_metrics.csv",
        aggregated_rows,
        [
            "alpha",
            "round",
            "phase",
            "num_seeds",
            *[
                f"{metric}_{stat}"
                for metric in METRICS
                for stat in ("mean", "std")
            ],
        ],
    )

    write_csv(
        summary_dir / "aggregation_effects.csv",
        aggregation_rows,
        [
            "alpha",
            "seed",
            "round",
            "aggregated",
            "mean_shift",
            "variance_shift",
            "covariance_shift",
            "gradient_shift",
            "gradient_direction_similarity",
            "gradient_norm_change",
            "gradient_cosine_change",
            "pairwise_mean_distance_change",
            "pairwise_covariance_distance_change",
            *MIXTURE_METRICS,
            "server_update_norm",
            "server_update_similarity",
            "post_to_next_pre_similarity",
        ],
    )

    write_csv(
        summary_dir / "round_change_comparison.csv",
        round_change_rows,
        [
            "alpha",
            "seed",
            "round",
            "aggregated",
            "previous_aggregated",
            *LOCAL_COMPARISON_FIELDS,
            *AGGREGATION_COMPARISON_FIELDS,
            *RATIO_FIELDS,
        ],
    )

    write_csv(
        summary_dir / "aggregated_change_comparison.csv",
        change_comparison_rows,
        [
            "alpha",
            "aggregated",
            "num_seeds",
            "num_rounds",
            *[
                f"{metric}_{stat}"
                for metric in COMPARISON_METRICS
                for stat in ("mean", "std")
            ],
        ],
    )

    write_csv(
        summary_dir / "per_seed_training_metrics.csv",
        training_rows,
        [
            "alpha",
            "seed",
            "round",
            "mean_loss",
            "test_loss",
            "test_accuracy",
        ],
    )

    write_csv(
        summary_dir / "aggregated_training_metrics.csv",
        aggregated_training_rows,
        [
            "alpha",
            "round",
            "num_seeds",
            "mean_loss_mean",
            "mean_loss_std",
            "test_loss_mean",
            "test_loss_std",
            "test_accuracy_mean",
            "test_accuracy_std",
        ],
    )

    # ----------------------------------------
    # 保存汇总报告
    # ----------------------------------------

    save_summary_report(
        summary_dir=summary_dir,
        expected_alphas=expected_alphas,
        expected_seeds=expected_seeds,
        num_rounds=num_rounds,
        early_stopping=early_stopping,
        aggregation_interval=aggregation_interval,
        per_seed_rows=per_seed_rows,
        aggregated_rows=aggregated_rows,
        aggregation_rows=aggregation_rows,
        round_change_rows=round_change_rows,
        change_comparison_rows=change_comparison_rows,
    )

    print("=" * 60)
    print("Heterogeneity study summarization completed.")
    print(f"Experiments       : {len(experiment_files)}")
    print(f"Per-seed records  : {len(per_seed_rows)}")
    print(f"Aggregated records: {len(aggregated_rows)}")
    print(f"Aggregation rows  : {len(aggregation_rows)}")
    print(f"Round changes     : {len(round_change_rows)}")
    print(f"Change comparison : {len(change_comparison_rows)}")
    print(f"Output directory  : {summary_dir}")
    print("=" * 60)


# ============================================================
# 10. 命令行入口
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description="Summarize SplitFedLoRA heterogeneity experiments."
    )

    parser.add_argument(
        "--input",
        type=str,
        default="outputs/I=1",
        help="实验结果根目录。",
    )

    args = parser.parse_args()

    summarize_study(args.input)


if __name__ == "__main__":
    main()