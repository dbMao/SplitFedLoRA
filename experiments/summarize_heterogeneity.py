import argparse
import csv
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev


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


def matrix_off_diagonal_mean(matrix):
    """计算矩阵非对角线元素的均值。"""
    values = []

    for i, row in enumerate(matrix):
        for j, value in enumerate(row):
            if i != j:
                values.append(float(value))

    return mean(values) if values else 0.0


def extract_phase_metrics(phase_data):
    """从一个诊断阶段提取标量指标。"""

    representation = phase_data["representation"]
    gradient = phase_data["gradient"]

    return {
        "mean_distance": matrix_off_diagonal_mean(
            representation["mean_l2_distance"]
        ),
        "covariance_distance": matrix_off_diagonal_mean(
            representation["covariance_frobenius_distance"]
        ),
        "gradient_cosine": matrix_off_diagonal_mean(
            gradient["cosine_similarity"]
        ),
        "gradient_norm": mean(
            gradient["gradient_norms"]
        ),
        "gradient_consistency_error": float(
            gradient["gradient_consistency_error"]
        ),
    }

def extract_change_metrics(change_data):
    """提取本地训练或聚合造成的变化。"""

    return {
        "mean_shift": mean(change_data["mean_shift"]),
        "variance_shift": mean(change_data["variance_shift"]),
        "covariance_shift": mean(change_data["covariance_shift"]),
        "gradient_shift": mean(change_data["gradient_shift"]),
        "gradient_direction_similarity": mean(
            change_data["gradient_direction_similarity"]
        ),
        "gradient_norm_change": mean(
            change_data["gradient_norm_change"]
        ),
        "gradient_cosine_change": matrix_off_diagonal_mean(
            change_data["gradient_cosine_change"]
        ),
        "pairwise_mean_distance_change": matrix_off_diagonal_mean(
            change_data["pairwise_mean_distance_change"]
        ),
        "pairwise_covariance_distance_change": matrix_off_diagonal_mean(
            change_data["pairwise_covariance_distance_change"]
        ),
    }


def write_csv(path, rows, fieldnames):
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def aggregate_metrics(rows):
    """按照 alpha、round、phase 对不同 seed 进行统计。"""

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
                stdev(values) if len(values) > 1 else 0.0
            )

        results.append(result)

    return results


def aggregate_training_metrics(rows):
    """按照 alpha、round 对不同 seed 的训练损失进行统计。"""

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

        values = [
            float(row["mean_loss"])
            for row in group
        ]

        results.append({
            "alpha": alpha,
            "round": round_id,
            "num_seeds": len(values),
            "mean_loss_mean": mean(values),
            "mean_loss_std": (
                stdev(values) if len(values) > 1 else 0.0
            ),
        })

    return results


def summarize_study(input_root):
    input_root = Path(input_root)

    if not input_root.exists():
        raise FileNotFoundError(
            f"实验目录不存在：{input_root}"
        )
    per_seed_rows = []
    aggregation_rows = []
    training_rows = []

    diagnostic_files = sorted(
        input_root.glob("alpha_*/seed_*/diagnostics.jsonl")
    )

    if not diagnostic_files:
        raise FileNotFoundError(
            f"没有找到 diagnostics.jsonl：{input_root}"
        )

    for file_path in diagnostic_files:

        alpha_match = re.fullmatch(
            r"alpha_([-+]?\d*\.?\d+)",
            file_path.parent.parent.name,
        )

        seed_match = re.fullmatch(
            r"seed_(\d+)",
            file_path.parent.name,
        )

        if not alpha_match or not seed_match:
            raise ValueError(
                f"无法从目录名解析 alpha 或 seed：{file_path}"
            )

        alpha = float(alpha_match.group(1))
        seed = int(seed_match.group(1))

        with file_path.open("r", encoding="utf-8") as f:
            for line_number, line in enumerate(f, start=1):

                if not line.strip():
                    continue

                record = json.loads(line)

                if not record.get("completed", False):
                    raise ValueError(
                        f"发现未完成的实验记录：{file_path}, "
                        f"line={line_number}"
                    )

                round_id = int(record["round"])
                diagnostics = record["diagnostics"]
                training_loss = record["training"]["mean_loss"]
                training_rows.append({
                    "alpha": alpha,
                    "seed": seed,
                    "round": round_id,
                    "mean_loss": float(training_loss),
                })
                # 三个阶段的诊断指标
                for phase in PHASES:

                    metrics = extract_phase_metrics(
                        diagnostics[phase]
                    )

                    row = {
                        "alpha": alpha,
                        "seed": seed,
                        "round": round_id,
                        "phase": phase,
                        **metrics,
                    }

                    per_seed_rows.append(row)

                # FedAvg 聚合影响
                changes = extract_change_metrics(
                    diagnostics["aggregation_change"]
                )

                aggregation_rows.append({
                    "alpha": alpha,
                    "seed": seed,
                    "round": round_id,
                    **changes,
                })

    # 跨种子统计
    aggregated_rows = aggregate_metrics(per_seed_rows)

    aggregated_training_rows = aggregate_training_metrics(
        training_rows
    )
    # 保存文件
    write_csv(
        input_root / "per_seed_metrics.csv",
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
        input_root / "aggregated_metrics.csv",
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
        input_root / "aggregation_effects.csv",
        aggregation_rows,
        [
            "alpha",
            "seed",
            "round",
            "mean_shift",
            "variance_shift",
            "covariance_shift",
            "gradient_shift",
            "gradient_direction_similarity",
            "gradient_norm_change",
            "gradient_cosine_change",
            "pairwise_mean_distance_change",
            "pairwise_covariance_distance_change",
        ],
    )
    write_csv(
        input_root / "per_seed_training_metrics.csv",
        training_rows,
        [
            "alpha",
            "seed",
            "round",
            "mean_loss",
        ],
    )

    write_csv(
        input_root / "aggregated_training_metrics.csv",
        aggregated_training_rows,
        [
            "alpha",
            "round",
            "num_seeds",
            "mean_loss_mean",
            "mean_loss_std",
        ],
    )
    print("=" * 55)
    print("Heterogeneity study summarization completed.")
    print(f"Experiments found: {len(diagnostic_files)}")
    print(f"Per-seed records: {len(per_seed_rows)}")
    print(f"Aggregated records: {len(aggregated_rows)}")
    print(f"Aggregation records: {len(aggregation_rows)}")
    print("=" * 55)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input",
        type=str,
        default="outputs/heterogeneity_study",
    )

    args = parser.parse_args()

    summarize_study(args.input)


if __name__ == "__main__":
    main()