from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


# =========================================
# 1. 路径配置
# =========================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "heterogeneity_pilot"
)

OUTPUT_DIR = DATA_DIR / "plots"

HETEROGENEITY_LEVELS = [
    0.0, 0.2, 0.4, 0.6, 0.8, 1.0
]


# =========================================
# 2. CSV 加载
# =========================================

def load_csv(filename):

    path = DATA_DIR / filename

    if not path.exists():
        raise FileNotFoundError(
            f"CSV file not found: {path}"
        )

    df = pd.read_csv(path)

    if df.empty:
        raise ValueError(
            f"CSV file is empty: {path}"
        )

    print(
        f"Loaded {filename}: {len(df)} rows"
    )

    return df


# =========================================
# 3. 检查必要字段
# =========================================

def check_columns(df, required_columns, filename):

    missing = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"{filename} is missing columns: {missing}"
        )


# =========================================
# 4. 创建图表保存函数
# =========================================

def save_figure(fig, filename):

    path = OUTPUT_DIR / filename

    fig.tight_layout()

    fig.savefig(
        path,
        dpi=200,
        bbox_inches="tight",
    )

    plt.close(fig)

    print(f"Saved: {path.name}")


# =========================================
# 5. 汇总数据预处理
# =========================================

def aggregate_summary(df):

    # 如果以后增加多个随机种子，
    # 自动对相同异构强度的数值进行平均。
    df = (
        df.groupby("heterogeneity", as_index=False)
        .mean(numeric_only=True)
    )

    return df.sort_values("heterogeneity")


# =========================================
# 6. 绘制三个阶段的指标变化
# =========================================

def plot_phase_comparison(
    df,
    metric,
    title,
    ylabel,
    filename,
):

    fig, ax = plt.subplots(figsize=(8, 5))

    phases = {
        "round_start": "Round Start",
        "pre_aggregation": "Pre-Aggregation",
        "post_aggregation": "Post-Aggregation",
    }

    for phase, label in phases.items():

        column = f"{phase}_{metric}"

        if column not in df.columns:
            raise ValueError(
                f"Missing column: {column}"
            )

        ax.plot(
            df["heterogeneity"],
            df[column],
            marker="o",
            label=label,
        )

    ax.set_xlabel("Heterogeneity strength (α)")

    ax.set_ylabel(ylabel)

    ax.set_title(title)

    ax.legend()

    ax.grid(True, alpha=0.3)

    save_figure(fig, filename)


# =========================================
# 7. 绘制聚合影响
# =========================================

def plot_aggregation_effect(
    df,
    metric,
    title,
    ylabel,
    filename,
):

    fig, ax = plt.subplots(figsize=(8, 5))

    column = f"aggregation_{metric}"

    ax.plot(
        df["heterogeneity"],
        df[column],
        marker="o",
    )

    # 零变化参考线
    ax.axhline(
        y=0,
        linestyle="--",
    )

    ax.set_xlabel("Heterogeneity strength (α)")

    ax.set_ylabel(ylabel)

    ax.set_title(title)

    ax.grid(True, alpha=0.3)

    save_figure(fig, filename)


# =========================================
# 8. 绘制训练过程中的逐轮变化
# =========================================

def plot_round_trends(
    df,
    metric,
    title,
    ylabel,
    filename,
    phase=None,
):

    if phase is not None:

        df = df[
            df["phase"] == phase
        ].copy()

    if df.empty:
        raise ValueError(
            f"No data available for phase={phase}"
        )

    fig, ax = plt.subplots(figsize=(9, 5))

    for alpha, group in df.groupby("heterogeneity"):

        group = group.sort_values("round")

        ax.plot(
            group["round"],
            group[metric],
            marker="o",
            label=f"α={alpha:.1f}",
        )

    ax.set_xlabel("Federated round")

    ax.set_ylabel(ylabel)

    ax.set_title(title)

    ax.legend(
        title="Heterogeneity"
    )

    ax.grid(True, alpha=0.3)

    save_figure(fig, filename)


# =========================================
# 9. 绘制表示距离和梯度相似度的关系
# =========================================

def plot_representation_gradient_relation(df):

    # 只看聚合前数据
    pre_df = df[
        df["phase"] == "pre_aggregation"
    ].copy()

    if pre_df.empty:
        raise ValueError(
            "No pre_aggregation records found."
        )

    fig, ax = plt.subplots(figsize=(8, 6))

    for alpha, group in pre_df.groupby("heterogeneity"):

        ax.scatter(
            group["mean_distance"],
            group["gradient_cosine_similarity"],
            label=f"α={alpha:.1f}",
        )

    ax.set_xlabel(
        "Intermediate representation mean distance"
    )

    ax.set_ylabel(
        "Server LoRA gradient cosine similarity"
    )

    ax.set_title(
        "Representation Difference vs Gradient Alignment"
    )

    ax.legend(
        title="Heterogeneity"
    )

    ax.grid(True, alpha=0.3)

    save_figure(
        fig,
        "07_representation_gradient_relation.png",
    )


# =========================================
# 10. 绘制最终 Loss
# =========================================

def plot_final_loss(df):

    summary = (
        df.groupby("heterogeneity", as_index=False)
        ["final_mean_loss"]
        .mean()
        .sort_values("heterogeneity")
    )

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.plot(
        summary["heterogeneity"],
        summary["final_mean_loss"],
        marker="o",
    )

    ax.set_xlabel("Heterogeneity strength (α)")

    ax.set_ylabel("Final training mean loss")

    ax.set_title(
        "Training Loss vs Heterogeneity"
    )

    ax.grid(True, alpha=0.3)

    save_figure(
        fig,
        "10_training_loss_vs_heterogeneity.png",
    )


# =========================================
# 11. 主程序
# =========================================

def main():

    print("\nLoading experiment CSV files...\n")

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # -------------------------------------
    # 加载四份 CSV
    # -------------------------------------

    summary = load_csv(
        "diagnostic_summary.csv"
    )

    timeseries = load_csv(
        "diagnostic_timeseries.csv"
    )

    aggregation = load_csv(
        "aggregation_effects.csv"
    )

    loss_summary = load_csv(
        "pilot_summary.csv"
    )

    # -------------------------------------
    # 检查字段
    # -------------------------------------

    check_columns(
        summary,
        [
            "heterogeneity",

            "round_start_mean_distance",
            "pre_aggregation_mean_distance",
            "post_aggregation_mean_distance",

            "round_start_covariance_distance",
            "pre_aggregation_covariance_distance",
            "post_aggregation_covariance_distance",

            "round_start_gradient_cosine_similarity",
            "pre_aggregation_gradient_cosine_similarity",
            "post_aggregation_gradient_cosine_similarity",

            "aggregation_mean_distance_change",
            "aggregation_covariance_distance_change",
            "aggregation_gradient_cosine_change",
        ],
        "diagnostic_summary.csv",
    )

    check_columns(
        timeseries,
        [
            "heterogeneity",
            "round",
            "phase",
            "mean_distance",
            "gradient_cosine_similarity",
        ],
        "diagnostic_timeseries.csv",
    )

    check_columns(
        aggregation,
        [
            "heterogeneity",
            "round",
            "mean_distance_change",
            "gradient_cosine_change",
        ],
        "aggregation_effects.csv",
    )

    check_columns(
        loss_summary,
        [
            "heterogeneity",
            "final_mean_loss",
        ],
        "pilot_summary.csv",
    )

    summary = aggregate_summary(summary)

    # =====================================
    # 图 1：中间表示均值距离
    # =====================================

    print("\nGenerating summary charts...")

    plot_phase_comparison(
        df=summary,
        metric="mean_distance",
        title="Representation Mean Distance vs Heterogeneity",
        ylabel="Mean distance (L2)",
        filename="01_mean_distance_vs_heterogeneity.png",
    )

    # =====================================
    # 图 2：协方差距离
    # =====================================

    plot_phase_comparison(
        df=summary,
        metric="covariance_distance",
        title="Representation Covariance Distance vs Heterogeneity",
        ylabel="Covariance distance (Frobenius)",
        filename="02_covariance_distance_vs_heterogeneity.png",
    )

    # =====================================
    # 图 3：梯度方向一致性
    # =====================================

    plot_phase_comparison(
        df=summary,
        metric="gradient_cosine_similarity",
        title="Gradient Alignment vs Heterogeneity",
        ylabel="Gradient cosine similarity",
        filename="03_gradient_cosine_vs_heterogeneity.png",
    )

    # =====================================
    # 图 4：聚合造成的均值距离变化
    # =====================================

    plot_aggregation_effect(
        df=summary,
        metric="mean_distance_change",
        title="Aggregation Effect on Representation Mean Distance",
        ylabel="Change in mean distance",
        filename="04_aggregation_mean_distance_change.png",
    )

    # =====================================
    # 图 5：聚合造成的协方差距离变化
    # =====================================

    plot_aggregation_effect(
        df=summary,
        metric="covariance_distance_change",
        title="Aggregation Effect on Covariance Distance",
        ylabel="Change in covariance distance",
        filename="05_aggregation_covariance_distance_change.png",
    )

    # =====================================
    # 图 6：聚合造成的梯度变化
    # =====================================

    plot_aggregation_effect(
        df=summary,
        metric="gradient_cosine_change",
        title="Aggregation Effect on Gradient Alignment",
        ylabel="Change in gradient cosine similarity",
        filename="06_aggregation_gradient_cosine_change.png",
    )

    # =====================================
    # 图 7：表示差异与梯度一致性的关系
    # =====================================

    print("\nGenerating relationship chart...")

    plot_representation_gradient_relation(
        timeseries
    )

    # =====================================
    # 图 8：逐轮均值距离
    # =====================================

    print("\nGenerating round trend charts...")

    plot_round_trends(
        df=timeseries,
        metric="mean_distance",
        title="Representation Mean Distance Across Rounds",
        ylabel="Mean distance (L2)",
        filename="08_mean_distance_across_rounds.png",
        phase="pre_aggregation",
    )

    # =====================================
    # 图 9：逐轮梯度余弦相似度
    # =====================================

    plot_round_trends(
        df=timeseries,
        metric="gradient_cosine_similarity",
        title="Gradient Alignment Across Rounds",
        ylabel="Gradient cosine similarity",
        filename="09_gradient_cosine_across_rounds.png",
        phase="pre_aggregation",
    )

    # =====================================
    # 图 10：逐轮聚合影响
    # =====================================

    plot_round_trends(
        df=aggregation,
        metric="gradient_cosine_change",
        title="Aggregation Effect on Gradient Alignment Across Rounds",
        ylabel="Change in gradient cosine similarity",
        filename="10_aggregation_gradient_change_across_rounds.png",
    )

    # =====================================
    # 图 11：最终 Loss
    # =====================================

    plot_final_loss(loss_summary)

    # =====================================
    # 完成
    # =====================================

    print("\n" + "=" * 55)

    print("All visualizations completed.")

    print(f"Output directory: {OUTPUT_DIR}")

    print("=" * 55)


if __name__ == "__main__":
    main()