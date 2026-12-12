import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt


# ============================================================
# Configuration
# ============================================================

PHASES = [
    "round_start",
    "pre_aggregation",
    "post_aggregation",
]

PHASE_LABELS = {
    "round_start": "Round Start",
    "pre_aggregation": "Pre-Aggregation",
    "post_aggregation": "Post-Aggregation",
}

FINAL_PHASE = "post_aggregation"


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
    output_dir.mkdir(parents=True, exist_ok=True)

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


def validate_aggregated_rows(rows, metrics):
    required = {
        "alpha",
        "round",
        "phase",
        "num_seeds",
    }

    for metric in metrics:
        required.add(f"{metric}_mean")
        required.add(f"{metric}_std")

    for row in rows:
        missing = required - row.keys()

        if missing:
            raise ValueError(
                f"Missing columns: {sorted(missing)}"
            )

        if int(row["num_seeds"]) < 1:
            raise ValueError(
                "num_seeds must be positive"
            )

        for metric in metrics:
            value = to_float(row[f"{metric}_mean"])
            std = to_float(row[f"{metric}_std"])

            if std < 0:
                raise ValueError(
                    f"Negative standard deviation: {metric}"
                )


# ============================================================
# Plot 1-4: Metric vs Heterogeneity
# ============================================================

def plot_metric_vs_alpha(
    rows,
    metric,
    title,
    ylabel,
    output_dir,
    filename,
):
    selected = [
        row for row in rows
        if row["phase"] == FINAL_PHASE
    ]

    if not selected:
        raise ValueError(
            f"No {FINAL_PHASE} records found"
        )

    # 每个 alpha 可能因早停在不同轮次结束。
    # 取所有 alpha 都能到达的最大公共轮次，
    # 保证横向比较时每个 alpha 都有数据点。
    rounds_by_alpha = {}

    for row in selected:

        alpha = float(row["alpha"])

        rounds_by_alpha[alpha] = max(
            rounds_by_alpha.get(alpha, 0),
            int(row["round"]),
        )

    final_round = min(rounds_by_alpha.values())

    selected = [
        row for row in selected
        if int(row["round"]) == final_round
    ]

    selected.sort(
        key=lambda row: float(row["alpha"])
    )

    alphas = [
        float(row["alpha"]) for row in selected
    ]

    values = [
        to_float(row[f"{metric}_mean"])
        for row in selected
    ]

    errors = [
        to_float(row[f"{metric}_std"])
        for row in selected
    ]

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.errorbar(
        alphas,
        values,
        yerr=errors,
        marker="o",
        markersize=6,
        capsize=4,
        linewidth=2,
    )

    ax.set_xlabel("Heterogeneity Level (α)")
    ax.set_ylabel(ylabel)
    ax.set_title(
        f"{title} (Round {final_round})"
    )

    ax.grid(True, alpha=0.3)

    save_figure(
        fig,
        output_dir,
        filename,
    )


# ============================================================
# Plot 5-6: Metric vs Training Round
# ============================================================

def plot_metric_vs_round(
    rows,
    metric,
    title,
    ylabel,
    output_dir,
    filename,
    alpha,
):
    selected = [
        row for row in rows
        if float(row["alpha"]) == float(alpha)
    ]

    if not selected:
        raise ValueError(
            f"No records found for alpha={alpha}"
        )

    fig, ax = plt.subplots(figsize=(9, 5))

    for phase in PHASES:

        phase_rows = [
            row for row in selected
            if row["phase"] == phase
        ]

        phase_rows.sort(
            key=lambda row: int(row["round"])
        )

        if not phase_rows:
            continue

        rounds = [
            int(row["round"])
            for row in phase_rows
        ]

        values = [
            to_float(row[f"{metric}_mean"])
            for row in phase_rows
        ]

        errors = [
            to_float(row[f"{metric}_std"])
            for row in phase_rows
        ]

        ax.plot(
            rounds,
            values,
            marker="o",
            markersize=3,
            linewidth=1.8,
            label=PHASE_LABELS[phase],
        )

        lower = [
            value - error
            for value, error in zip(values, errors)
        ]

        upper = [
            value + error
            for value, error in zip(values, errors)
        ]

        ax.fill_between(
            rounds,
            lower,
            upper,
            alpha=0.15,
        )

    ax.set_xlabel("Training Round")
    ax.set_ylabel(ylabel)

    ax.set_title(
        f"{title} (α={alpha})"
    )

    ax.legend()
    ax.grid(True, alpha=0.3)

    save_figure(
        fig,
        output_dir,
        filename,
    )


# ============================================================
# Plot 7: Aggregation Effects
# ============================================================

def aggregate_effects_by_seed(rows):
    """
    Step 1:
        Average each metric over rounds within each seed.

    Step 2:
        Calculate mean/std across seeds.
    """

    seed_groups = group_by(
        rows,
        ["alpha", "seed"],
    )

    metrics = [
        "mean_shift",
        "covariance_shift",
        "gradient_shift",
        "gradient_direction_similarity",
        "gradient_cosine_change",
        "pairwise_mean_distance_change",
        "pairwise_covariance_distance_change",
    ]

    per_seed = []

    for (alpha, seed), group in seed_groups.items():

        result = {
            "alpha": float(alpha),
            "seed": int(seed),
        }

        for metric in metrics:
            result[metric] = mean([
                to_float(row[metric])
                for row in group
            ])

        per_seed.append(result)

    alpha_groups = group_by(
        per_seed,
        ["alpha"],
    )

    summary = []

    for (alpha,), group in sorted(
        alpha_groups.items(),
        key=lambda item: float(item[0][0]),
    ):

        result = {
            "alpha": float(alpha),
            "num_seeds": len(group),
        }

        for metric in metrics:

            avg, std = mean_std([
                row[metric] for row in group
            ])

            result[f"{metric}_mean"] = avg
            result[f"{metric}_std"] = std

        summary.append(result)

    return summary


def plot_aggregation_effects(
    rows,
    output_dir,
):
    summary = aggregate_effects_by_seed(rows)

    metrics = [
        (
            "pairwise_mean_distance_change",
            "Change in Mean Distance",
            "07a_aggregation_mean_distance",
        ),
        (
            "pairwise_covariance_distance_change",
            "Change in Covariance Distance",
            "07b_aggregation_covariance_distance",
        ),
        (
            "gradient_cosine_change",
            "Change in Gradient Cosine",
            "07c_aggregation_gradient_cosine",
        ),
    ]

    for metric, ylabel, filename in metrics:

        alphas = [
            row["alpha"] for row in summary
        ]

        values = [
            row[f"{metric}_mean"]
            for row in summary
        ]

        errors = [
            row[f"{metric}_std"]
            for row in summary
        ]

        fig, ax = plt.subplots(figsize=(8, 5))

        ax.errorbar(
            alphas,
            values,
            yerr=errors,
            marker="o",
            capsize=4,
            linewidth=2,
        )

        ax.axhline(
            0,
            linestyle="--",
            linewidth=1,
        )

        ax.set_xlabel("Heterogeneity Level (α)")
        ax.set_ylabel(ylabel)
        ax.set_title(ylabel + " after FedAvg")

        ax.grid(True, alpha=0.3)

        save_figure(
            fig,
            output_dir,
            filename,
        )


# ============================================================
# Plot 8: Training Loss
# ============================================================

def plot_training_loss(
    rows,
    output_dir,
):
    rounds_by_alpha = {}

    for row in rows:

        alpha = float(row["alpha"])

        rounds_by_alpha[alpha] = max(
            rounds_by_alpha.get(alpha, 0),
            int(row["round"]),
        )

    final_round = min(rounds_by_alpha.values())

    selected = [
        row for row in rows
        if int(row["round"]) == final_round
    ]

    selected.sort(
        key=lambda row: float(row["alpha"])
    )

    alphas = [
        float(row["alpha"])
        for row in selected
    ]

    values = [
        to_float(row["mean_loss_mean"])
        for row in selected
    ]

    errors = [
        to_float(row["mean_loss_std"])
        for row in selected
    ]

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.errorbar(
        alphas,
        values,
        yerr=errors,
        marker="o",
        capsize=4,
        linewidth=2,
    )

    ax.set_xlabel("Heterogeneity Level (α)")
    ax.set_ylabel("Training Loss")
    ax.set_title(
        f"Training Loss vs Heterogeneity (Round {final_round})"
    )

    ax.grid(True, alpha=0.3)

    save_figure(
        fig,
        output_dir,
        "08_training_loss_vs_alpha",
    )


# ============================================================
# Main Visualization Pipeline
# ============================================================

def visualize_heterogeneity(input_root, alpha_for_timeseries=0.6):

    input_root = Path(input_root)

    plots_dir = input_root / "plots"

    # --------------------------------------------------------
    # 1. Read and validate aggregated metrics first
    # --------------------------------------------------------

    aggregated = read_csv(
        input_root / "aggregated_metrics.csv"
    )

    validate_aggregated_rows(
        aggregated,
        [
            "mean_distance",
            "covariance_distance",
            "gradient_cosine",
            "gradient_norm",
            "gradient_consistency_error",
        ],
    )

    # --------------------------------------------------------
    # 2. Read remaining CSV files
    # --------------------------------------------------------

    effects = read_csv(
        input_root / "aggregation_effects.csv"
    )

    training = read_csv(
        input_root / "aggregated_training_metrics.csv"
    )

    # --------------------------------------------------------
    # 3. Plot 1-4
    # --------------------------------------------------------

    plot_specs = [
        (
            "mean_distance",
            "Mean Representation Distance vs Heterogeneity",
            "Mean Distance",
            "01_mean_distance_vs_alpha",
        ),
        (
            "covariance_distance",
            "Covariance Distance vs Heterogeneity",
            "Covariance Distance",
            "02_covariance_distance_vs_alpha",
        ),
        (
            "gradient_cosine",
            "Gradient Direction Consistency vs Heterogeneity",
            "Gradient Cosine Similarity",
            "03_gradient_cosine_vs_alpha",
        ),
        (
            "gradient_norm",
            "Gradient Norm vs Heterogeneity",
            "Gradient Norm",
            "04_gradient_norm_vs_alpha",
        ),
    ]

    for metric, title, ylabel, filename in plot_specs:

        plot_metric_vs_alpha(
            aggregated,
            metric,
            title,
            ylabel,
            plots_dir,
            filename,
        )

    # --------------------------------------------------------
    # 4. Plot 5-6
    # --------------------------------------------------------

    plot_metric_vs_round(
        aggregated,
        "gradient_cosine",
        "Gradient Cosine Similarity over Training",
        "Gradient Cosine Similarity",
        plots_dir,
        "05_gradient_cosine_vs_round",
        alpha_for_timeseries,
    )

    plot_metric_vs_round(
        aggregated,
        "mean_distance",
        "Representation Distance over Training",
        "Mean Distance",
        plots_dir,
        "06_mean_distance_vs_round",
        alpha_for_timeseries,
    )

    # --------------------------------------------------------
    # 5. Plot 7
    # --------------------------------------------------------

    plot_aggregation_effects(
        effects,
        plots_dir,
    )

    # --------------------------------------------------------
    # 6. Plot 8
    # --------------------------------------------------------

    plot_training_loss(
        training,
        plots_dir,
    )

    print("=" * 55)
    print("Heterogeneity visualization completed.")
    print(f"Input directory: {input_root}")
    print(f"Output directory: {plots_dir}")
    print("Generated figures: 10")
    print("Formats: PNG and PDF")
    print("=" * 55)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input",
        type=str,
        default="outputs/heterogeneity_study",
    )

    parser.add_argument(
        "--timeseries-alpha",
        type=float,
        default=0.6,
    )

    args = parser.parse_args()

    visualize_heterogeneity(
        args.input,
        alpha_for_timeseries=args.timeseries_alpha,
    )


if __name__ == "__main__":
    main()