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
        )

    fig.suptitle(suptitle)

    fig.tight_layout()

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
        default="outputs/heterogeneity_study",
    )

    args = parser.parse_args()

    visualize_heterogeneity(args.input)


if __name__ == "__main__":
    main()
