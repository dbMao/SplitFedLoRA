import csv
import json
from pathlib import Path
from statistics import mean


HETEROGENEITY_LEVELS = [
    0.0,
    0.2,
    0.4,
    0.6,
    0.8,
    1.0,
]

SEED = 123


def get_pairwise_value(matrix):
    """
    获取两个客户端之间的距离或余弦相似度。
    """

    return matrix[0][1]


def extract_phase_metrics(
    record,
    alpha,
    seed,
    phase,
):
    """
    提取某个 Round、某个诊断阶段的指标。
    """

    snapshot = record["diagnostics"][phase]

    representation = snapshot["representation"]
    gradient = snapshot["gradient"]

    return {
        "heterogeneity": alpha,
        "seed": seed,
        "round": record["round"],
        "phase": phase,

        "mean_distance": get_pairwise_value(
            representation["mean_l2_distance"]
        ),

        "covariance_distance": get_pairwise_value(
            representation["covariance_frobenius_distance"]
        ),

        "gradient_cosine_similarity": get_pairwise_value(
            gradient["cosine_similarity"]
        ),

        "gradient_norm_client_0": gradient["gradient_norms"][0],

        "gradient_norm_client_1": gradient["gradient_norms"][1],

        "gradient_consistency_error": gradient[
            "gradient_consistency_error"
        ],

        "mean_loss": record["training"]["mean_loss"],
    }


def extract_aggregation_effects(
    record,
    alpha,
    seed,
):
    """
    提取客户端参数聚合前后的变化。
    """

    diagnostics = record["diagnostics"]

    change = diagnostics["aggregation_change"]

    pre_gradient = diagnostics[
        "pre_aggregation"
    ]["gradient"]

    post_gradient = diagnostics[
        "post_aggregation"
    ]["gradient"]

    return {
        "heterogeneity": alpha,
        "seed": seed,
        "round": record["round"],

        "mean_distance_before": get_pairwise_value(
            diagnostics["pre_aggregation"]["representation"]["mean_l2_distance"]
        ),

        "mean_distance_after": get_pairwise_value(
            diagnostics["post_aggregation"]["representation"]["mean_l2_distance"]
        ),

        "mean_distance_change": get_pairwise_value(
            change["pairwise_mean_distance_change"]
        ),

        "covariance_distance_before": get_pairwise_value(
            diagnostics["pre_aggregation"]["representation"]["covariance_frobenius_distance"]
        ),

        "covariance_distance_after": get_pairwise_value(
            diagnostics["post_aggregation"]["representation"]["covariance_frobenius_distance"]
        ),

        "covariance_distance_change": get_pairwise_value(
            change["pairwise_covariance_distance_change"]
        ),

        "gradient_cosine_before": get_pairwise_value(
            pre_gradient["cosine_similarity"]
        ),

        "gradient_cosine_after": get_pairwise_value(
            post_gradient["cosine_similarity"]
        ),

        "gradient_cosine_change": get_pairwise_value(
            change["gradient_cosine_change"]
        ),

        "mean_shift_client_0": change["mean_shift"][0],

        "mean_shift_client_1": change["mean_shift"][1],

        "gradient_shift_client_0": change["gradient_shift"][0],

        "gradient_shift_client_1": change["gradient_shift"][1],

        "gradient_direction_similarity_client_0": (
            change["gradient_direction_similarity"][0]
        ),

        "gradient_direction_similarity_client_1": (
            change["gradient_direction_similarity"][1]
        ),
    }


def write_csv(path, rows):

    if not rows:
        return

    with open(
        path,
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0].keys()),
        )

        writer.writeheader()
        writer.writerows(rows)


def build_alpha_summary(
    phase_rows,
    aggregation_rows,
):
    """
    按异构强度汇总十轮实验的平均指标。

    注意：这里的标准偏差暂未计算，
    因为当前只有一个随机种子。
    """

    summary = []

    for alpha in HETEROGENEITY_LEVELS:

        item = {
            "heterogeneity": alpha,
        }

        for phase in (
            "round_start",
            "pre_aggregation",
            "post_aggregation",
        ):

            selected = [
                row for row in phase_rows
                if row["heterogeneity"] == alpha
                and row["phase"] == phase
            ]

            for metric in (
                "mean_distance",
                "covariance_distance",
                "gradient_cosine_similarity",
            ):

                values = [
                    row[metric]
                    for row in selected
                ]

                item[f"{phase}_{metric}"] = mean(values)

        selected_aggregation = [
            row for row in aggregation_rows
            if row["heterogeneity"] == alpha
        ]

        for metric in (
            "mean_distance_change",
            "covariance_distance_change",
            "gradient_cosine_change",
            "gradient_shift_client_0",
            "gradient_shift_client_1",
        ):

            values = [
                row[metric]
                for row in selected_aggregation
            ]

            item[f"aggregation_{metric}"] = mean(values)

        summary.append(item)

    return summary


def main():

    project_root = Path(__file__).resolve().parents[1]

    root = (
        project_root
        / "outputs"
        / "heterogeneity_pilot"
    )

    if not root.exists():
        raise FileNotFoundError(root)

    phase_rows = []
    aggregation_rows = []

    # =====================================
    # 1. 遍历六组实验
    # =====================================

    for alpha in HETEROGENEITY_LEVELS:

        diagnostics_path = (
            root
            / f"alpha_{alpha:.1f}"
            / f"seed_{SEED}"
            / "diagnostics.jsonl"
        )

        if not diagnostics_path.exists():
            raise FileNotFoundError(
                diagnostics_path
            )

        with open(
            diagnostics_path,
            "r",
            encoding="utf-8",
        ) as file:

            for line in file:

                record = json.loads(line)

                # 提取三个时间点
                for phase in (
                    "round_start",
                    "pre_aggregation",
                    "post_aggregation",
                ):

                    phase_rows.append(
                        extract_phase_metrics(
                            record=record,
                            alpha=alpha,
                            seed=SEED,
                            phase=phase,
                        )
                    )

                # 提取聚合造成的变化
                aggregation_rows.append(
                    extract_aggregation_effects(
                        record=record,
                        alpha=alpha,
                        seed=SEED,
                    )
                )

    # =====================================
    # 2. 保存逐轮诊断数据
    # =====================================

    write_csv(
        root / "diagnostic_timeseries.csv",
        phase_rows,
    )

    write_csv(
        root / "aggregation_effects.csv",
        aggregation_rows,
    )

    # =====================================
    # 3. 生成异构强度汇总
    # =====================================

    summary = build_alpha_summary(
        phase_rows,
        aggregation_rows,
    )

    write_csv(
        root / "diagnostic_summary.csv",
        summary,
    )

    # =====================================
    # 4. 输出结果
    # =====================================

    print("\nDiagnostic extraction completed.")

    print(
        f"Phase records: {len(phase_rows)}"
    )

    print(
        f"Aggregation records: {len(aggregation_rows)}"
    )

    print("\nSaved files:")

    print(root / "diagnostic_timeseries.csv")

    print(root / "aggregation_effects.csv")

    print(root / "diagnostic_summary.csv")


if __name__ == "__main__":
    main()