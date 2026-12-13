import argparse
import csv

from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt


# ============================================================
# CSV Utilities
# ============================================================

def read_csv(path):

    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(
            f"Required CSV file not found: {path}"
        )

    with path.open(
        "r",
        newline="",
        encoding="utf-8-sig",
    ) as f:

        rows = list(csv.DictReader(f))

    if not rows:
        raise ValueError(
            f"CSV file is empty: {path}"
        )

    return rows


def read_optional_csv(path):

    path = Path(path)

    if not path.exists():
        return []

    return read_csv(path)


def to_bool(value):

    return str(value).strip().lower() in {
        "true",
        "1",
        "yes",
    }


def to_float(value):

    result = float(value)

    if not (
        result == result
        and abs(result) != float("inf")
    ):
        raise ValueError(
            f"Invalid numeric value: {value}"
        )

    return result


def group_by(rows, keys):

    grouped = defaultdict(list)

    for row in rows:
        key = tuple(row[k] for k in keys)
        grouped[key].append(row)

    return grouped


def mean_std(values):

    values = [float(v) for v in values]

    return (
        mean(values),
        stdev(values) if len(values) > 1 else 0.0,
    )


def save_figure(fig, output_dir, filename):

    output_dir = Path(output_dir)

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    png_path = output_dir / f"{filename}.png"
    pdf_path = output_dir / f"{filename}.pdf"

    fig.savefig(
        png_path,
        dpi=300,
        bbox_inches="tight",
    )

    fig.savefig(
        pdf_path,
        bbox_inches="tight",
    )

    plt.close(fig)


def clear_previous_figures(output_dir):

    output_dir = Path(output_dir)

    if not output_dir.exists():
        return

    for pattern in ("*.png", "*.pdf"):

        for path in output_dir.glob(pattern):
            path.unlink()


def metric_available(rows, metric):

    return any(
        row.get(metric) not in (None, "")
        for row in rows
    )


# ============================================================
# Plotting
# ============================================================

def plot_metric_panel(
    ax,
    rows,
    metric,
    title,
    ylabel,
    reference_line=None,
):

    grouped = group_by(rows, ["alpha", "round"])

    alphas = sorted({
        float(key[0])
        for key in grouped
    })

    for alpha in alphas:

        points = []

        for (alpha_key, round_key), group in grouped.items():

            if float(alpha_key) != alpha:
                continue

            values = [
                to_float(row[metric])
                for row in group
                if row.get(metric) not in (None, "")
            ]

            if not values:
                continue

            avg, std = mean_std(values)

            points.append(
                (int(round_key), avg, std)
            )

        points.sort()

        if not points:
            continue

        rounds = [point[0] for point in points]
        values = [point[1] for point in points]
        errors = [point[2] for point in points]

        ax.plot(
            rounds,
            values,
            marker="o",
            markersize=4,
            linewidth=1.8,
            label=f"α={alpha:g}",
        )

        ax.fill_between(
            rounds,
            [
                value - error
                for value, error in zip(values, errors)
            ],
            [
                value + error
                for value, error in zip(values, errors)
            ],
            alpha=0.15,
        )

    if reference_line is not None:

        ax.axhline(
            reference_line,
            color="black",
            linestyle="--",
            linewidth=1.0,
            alpha=0.6,
        )

    ax.set_xlabel("Training Round")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)


def plot_effect_panels(
    rows,
    panel_specs,
    suptitle,
    filename,
    output_dir,
    reference_line=None,
):
    """
    panel_specs: [(metric, title, ylabel), ...]
    会自动跳过缺失的指标。
    """

    available_specs = [
        spec for spec in panel_specs
        if metric_available(rows, spec[0])
    ]

    if not available_specs:

        print(
            f"Skipping {filename}: required metrics "
            f"not available; rerun training to generate them."
        )

        return False

    fig, axes = plt.subplots(
        1,
        len(available_specs),
        figsize=(6 * len(available_specs), 5),
        squeeze=False,
    )

    axes = axes[0]

    if len(available_specs) == 1:
        axes = [axes]

    for ax, (metric, title, ylabel) in zip(
        axes,
        available_specs,
    ):

        plot_metric_panel(
            ax,
            rows,
            metric,
            title,
            ylabel,
            reference_line=reference_line,
        )

    fig.suptitle(suptitle)

    fig.tight_layout()

    save_figure(
        fig,
        output_dir,
        filename,
    )

    return True


def collect_round_values(
    rows,
    metric,
    aggregated_filter=None,
    alpha_filter=None,
):
    """按 round 汇总某个指标（跨 seed 的均值/标准差）。"""

    grouped = defaultdict(list)

    for row in rows:

        if alpha_filter is not None:

            if float(row["alpha"]) != alpha_filter:
                continue

        if aggregated_filter is not None:

            if to_bool(row["aggregated"]) != aggregated_filter:
                continue

        value = row.get(metric)

        if value in (None, ""):
            continue

        grouped[int(row["round"])].append(
            float(value)
        )

    return {
        round_id: mean_std(values)
        for round_id, values in grouped.items()
        if values
    }


def plot_local_vs_aggregation_panel(
    ax,
    rows,
    local_metric,
    aggregation_metric,
    title,
    ylabel,
):
    """
    同一张图上对比：
      - 普通本地训练造成的表示变化（非聚合轮）
      - 聚合边界造成的表示变化（聚合轮）
    """

    alphas = sorted({
        float(row["alpha"])
        for row in rows
    })

    for index, alpha in enumerate(alphas):

        color = plt.cm.tab10(index % 10)

        has_non_aggregation_round = any(
            float(row["alpha"]) == alpha
            and not to_bool(row["aggregated"])
            for row in rows
        )

        # I=1 时没有非聚合轮，用全部轮的本地训练变化作基线。
        local_filter = (
            False
            if has_non_aggregation_round
            else None
        )

        local_points = collect_round_values(
            rows,
            local_metric,
            aggregated_filter=local_filter,
            alpha_filter=alpha,
        )

        aggregation_points = collect_round_values(
            rows,
            aggregation_metric,
            aggregated_filter=True,
            alpha_filter=alpha,
        )

        if local_points:

            rounds = sorted(local_points)
            values = [
                local_points[r][0]
                for r in rounds
            ]
            errors = [
                local_points[r][1]
                for r in rounds
            ]

            label = (
                f"α={alpha:g} local (non-agg)"
                if has_non_aggregation_round
                else f"α={alpha:g} local (all rounds)"
            )

            ax.plot(
                rounds,
                values,
                marker="o",
                markersize=4,
                linewidth=1.8,
                color=color,
                label=label,
            )

            ax.fill_between(
                rounds,
                [
                    value - error
                    for value, error in zip(values, errors)
                ],
                [
                    value + error
                    for value, error in zip(values, errors)
                ],
                color=color,
                alpha=0.12,
            )

        if aggregation_points:

            rounds = sorted(aggregation_points)
            values = [
                aggregation_points[r][0]
                for r in rounds
            ]
            errors = [
                aggregation_points[r][1]
                for r in rounds
            ]

            ax.plot(
                rounds,
                values,
                marker="s",
                markersize=4,
                linewidth=1.8,
                linestyle="--",
                color=color,
                label=f"α={alpha:g} aggregation",
            )

            ax.fill_between(
                rounds,
                [
                    value - error
                    for value, error in zip(values, errors)
                ],
                [
                    value + error
                    for value, error in zip(values, errors)
                ],
                color=color,
                alpha=0.12,
            )

    ax.set_xlabel("Training Round")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)


def plot_local_vs_aggregation(
    rows,
    panel_specs,
    suptitle,
    filename,
    output_dir,
):
    """panel_specs: [(local_metric, aggregation_metric, title, ylabel), ...]"""

    available_specs = [
        spec
        for spec in panel_specs
        if metric_available(rows, spec[0])
        and metric_available(rows, spec[1])
    ]

    if not available_specs:

        print(
            f"Skipping {filename}: required metrics "
            f"not available; rerun training/summarization."
        )
        return False

    fig, axes = plt.subplots(
        1,
        len(available_specs),
        figsize=(6.5 * len(available_specs), 5),
        squeeze=False,
    )

    axes = axes[0]

    if len(available_specs) == 1:
        axes = [axes]

    for ax, spec in zip(axes, available_specs):

        (
            local_metric,
            aggregation_metric,
            title,
            ylabel,
        ) = spec

        plot_local_vs_aggregation_panel(
            ax,
            rows,
            local_metric,
            aggregation_metric,
            title,
            ylabel,
        )

    fig.suptitle(suptitle)
    fig.tight_layout()

    save_figure(
        fig,
        output_dir,
        filename,
    )

    return True


def plot_local_shift_by_round_type(
    rows,
    local_metric,
    title,
    ylabel,
    filename,
    output_dir,
):
    """
    对比聚合轮和非聚合轮上的本地训练漂移。
    """

    if not metric_available(rows, local_metric):

        print(
            f"Skipping {filename}: {local_metric} not available."
        )
        return False

    alphas = sorted({
        float(row["alpha"])
        for row in rows
    })

    non_aggregation_means = []
    non_aggregation_stds = []
    aggregation_means = []
    aggregation_stds = []

    for alpha in alphas:

        non_values = [
            float(row[local_metric])
            for row in rows
            if float(row["alpha"]) == alpha
            and not to_bool(row["aggregated"])
            and row.get(local_metric) not in (None, "")
        ]

        aggregation_values = [
            float(row[local_metric])
            for row in rows
            if float(row["alpha"]) == alpha
            and to_bool(row["aggregated"])
            and row.get(local_metric) not in (None, "")
        ]

        non_mean, non_std = (
            mean_std(non_values)
            if non_values
            else (0.0, 0.0)
        )

        aggregation_mean, aggregation_std = (
            mean_std(aggregation_values)
            if aggregation_values
            else (0.0, 0.0)
        )

        non_aggregation_means.append(non_mean)
        non_aggregation_stds.append(non_std)
        aggregation_means.append(aggregation_mean)
        aggregation_stds.append(aggregation_std)

    x = list(range(len(alphas)))
    width = 0.36

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.bar(
        [value - width / 2 for value in x],
        non_aggregation_means,
        width,
        yerr=non_aggregation_stds,
        capsize=4,
        label="non-aggregation rounds",
    )

    ax.bar(
        [value + width / 2 for value in x],
        aggregation_means,
        width,
        yerr=aggregation_stds,
        capsize=4,
        label="aggregation rounds",
    )

    ax.set_xticks(x)
    ax.set_xticklabels([
        f"α={alpha:g}"
        for alpha in alphas
    ])
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)

    save_figure(
        fig,
        output_dir,
        filename,
    )

    return True


def plot_training_loss_vs_round(
    rows,
    output_dir,
):

    grouped = group_by(rows, ["alpha"])

    fig, ax = plt.subplots(figsize=(9, 5))

    for (alpha,), group in sorted(
        grouped.items(),
        key=lambda item: float(item[0][0]),
    ):

        group = sorted(
            group,
            key=lambda row: int(row["round"]),
        )

        rounds = [
            int(row["round"])
            for row in group
        ]

        values = [
            to_float(row["mean_loss_mean"])
            for row in group
        ]

        errors = [
            to_float(row["mean_loss_std"])
            for row in group
        ]

        ax.plot(
            rounds,
            values,
            marker="o",
            markersize=4,
            linewidth=1.8,
            label=f"α={float(alpha):g}",
        )

        ax.fill_between(
            rounds,
            [
                value - error
                for value, error in zip(values, errors)
            ],
            [
                value + error
                for value, error in zip(values, errors)
            ],
            alpha=0.15,
        )

    ax.set_xlabel("Training Round")
    ax.set_ylabel("Training Loss")
    ax.set_title("Training Loss over Rounds")
    ax.legend()
    ax.grid(True, alpha=0.3)

    save_figure(
        fig,
        output_dir,
        "04_training_loss_vs_round",
    )


# ============================================================
# Main Pipeline
# ============================================================

def visualize_heterogeneity(input_root):

    input_root = Path(input_root)

    summary_dir = input_root / "summary"

    plots_dir = input_root / "plots"

    effects = read_csv(
        summary_dir / "aggregation_effects.csv"
    )

    training = read_csv(
        summary_dir / "aggregated_training_metrics.csv"
    )

    round_changes = read_optional_csv(
        summary_dir / "round_change_comparison.csv"
    )

    clear_previous_figures(plots_dir)

    # --------------------------------------------------------
    # 1. Aggregation-induced activation distribution shift
    # --------------------------------------------------------

    plot_effect_panels(
        effects,
        [
            (
                "mean_shift",
                "Activation Mean Shift after FedAvg",
                "Mean Shift",
            ),
            (
                "covariance_shift",
                "Activation Covariance Shift after FedAvg",
                "Covariance Shift",
            ),
        ],
        "Activation Distribution Shift after FedAvg",
        "01_activation_shift_vs_round",
        plots_dir,
    )

    # --------------------------------------------------------
    # 2. Server gradient change at the aggregation boundary
    # --------------------------------------------------------

    plot_effect_panels(
        effects,
        [
            (
                "gradient_direction_similarity",
                "Gradient Direction Similarity (Pre vs Post)",
                "Cosine Similarity",
            ),
            (
                "gradient_shift",
                "Gradient L2 Shift (Pre vs Post)",
                "Gradient L2 Shift",
            ),
        ],
        "Server Gradient Change after FedAvg",
        "02_server_gradient_change_vs_round",
        plots_dir,
    )

    # --------------------------------------------------------
    # 3. Cross-round trajectory stability
    # --------------------------------------------------------

    plot_effect_panels(
        effects,
        [
            (
                "post_to_next_pre_similarity",
                "Post-Aggregation to Next Pre-Aggregation",
                "Cosine Similarity",
            ),
            (
                "server_update_similarity",
                "Adjacent Server Update Direction",
                "Cosine Similarity",
            ),
        ],
        "Cross-Round Trajectory Stability",
        "03_trajectory_stability_vs_round",
        plots_dir,
    )

    # --------------------------------------------------------
    # 4. Convergence speed
    # --------------------------------------------------------

    plot_training_loss_vs_round(
        training,
        plots_dir,
    )

    # --------------------------------------------------------
    # 5. Local training drift vs aggregation boundary drift
    # --------------------------------------------------------

    if round_changes:

        use_mixture_metrics = (
            metric_available(
                round_changes,
                "local_mixture_mean_shift",
            )
            and metric_available(
                round_changes,
                "aggregation_mixture_mean_shift",
            )
        )

        if use_mixture_metrics:

            local_mean = "local_mixture_mean_shift"
            aggregation_mean = "aggregation_mixture_mean_shift"
            local_covariance = "local_mixture_covariance_shift"
            aggregation_covariance = (
                "aggregation_mixture_covariance_shift"
            )
            ratio_mean = "mixture_mean_shift_ratio"
            ratio_covariance = "mixture_covariance_shift_ratio"

        else:

            local_mean = "local_mean_shift"
            aggregation_mean = "aggregation_mean_shift"
            local_covariance = "local_covariance_shift"
            aggregation_covariance = (
                "aggregation_covariance_shift"
            )
            ratio_mean = "mean_shift_ratio"
            ratio_covariance = "covariance_shift_ratio"

        plot_local_vs_aggregation(
            round_changes,
            [
                (
                    local_mean,
                    aggregation_mean,
                    "Local Training vs Aggregation: Mean Shift",
                    "Mean Shift",
                ),
                (
                    local_covariance,
                    aggregation_covariance,
                    "Local Training vs Aggregation: Covariance Shift",
                    "Covariance Shift",
                ),
            ],
            "Local Training Drift vs Aggregation Boundary Drift",
            "05_local_vs_aggregation_shift_vs_round",
            plots_dir,
        )

        plot_effect_panels(
            round_changes,
            [
                (
                    ratio_mean,
                    "Aggregation / Local Mean Shift Ratio",
                    "Ratio",
                ),
                (
                    ratio_covariance,
                    "Aggregation / Local Covariance Shift Ratio",
                    "Ratio",
                ),
            ],
            "Aggregation Boundary Drift Relative to Local Training",
            "06_change_ratio_vs_round",
            plots_dir,
            reference_line=1.0,
        )

        plot_local_shift_by_round_type(
            round_changes,
            local_mean,
            "Local Drift on Aggregation vs Non-Aggregation Rounds",
            "Mean Shift",
            "07_local_shift_by_round_type_mean",
            plots_dir,
        )

        plot_local_shift_by_round_type(
            round_changes,
            local_covariance,
            "Local Covariance Drift on Aggregation vs Non-Aggregation Rounds",
            "Covariance Shift",
            "08_local_shift_by_round_type_covariance",
            plots_dir,
        )

    else:

        print(
            "Skipping local-vs-aggregation plots: "
            "round_change_comparison.csv not found."
        )

    figure_count = len(
        list(plots_dir.glob("*.png"))
    )

    print("=" * 55)
    print("Heterogeneity visualization completed.")
    print(f"Input directory: {input_root}")
    print(f"Output directory: {plots_dir}")
    print(f"Generated figures: {figure_count}")
    print("Formats: PNG and PDF")
    print("=" * 55)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input",
        type=str,
        default="outputs/I=1",
    )

    args = parser.parse_args()

    visualize_heterogeneity(args.input)


if __name__ == "__main__":
    main()
