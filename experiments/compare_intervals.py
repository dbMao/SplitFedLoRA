"""Compare local-training drift and aggregation-boundary drift across I.

Each study directory is expected to look like:

    outputs/I=1/summary/round_change_comparison.csv
    outputs/I=5/summary/round_change_comparison.csv

Run `experiments.summarize_heterogeneity` for each study first.
"""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt


COMPARISON_FIELDS = [
    "interval",
    "alpha",
    "metric_source",
    "num_seeds",
    "num_non_aggregation_rounds",
    "num_aggregation_rounds",

    "local_mean_shift_mean",
    "local_mean_shift_std",
    "aggregation_mean_shift_mean",
    "aggregation_mean_shift_std",
    "mean_shift_ratio_mean",
    "mean_shift_ratio_std",

    "local_covariance_shift_mean",
    "local_covariance_shift_std",
    "aggregation_covariance_shift_mean",
    "aggregation_covariance_shift_std",
    "covariance_shift_ratio_mean",
    "covariance_shift_ratio_std",

    "local_on_aggregation_mean_shift_mean",
    "local_on_aggregation_mean_shift_std",
    "local_on_nonaggregation_mean_shift_mean",
    "local_on_nonaggregation_mean_shift_std",

    "local_on_aggregation_covariance_shift_mean",
    "local_on_aggregation_covariance_shift_std",
    "local_on_nonaggregation_covariance_shift_mean",
    "local_on_nonaggregation_covariance_shift_std",
]


def read_csv(path):

    with Path(path).open(
        "r",
        newline="",
        encoding="utf-8-sig",
    ) as f:

        return list(csv.DictReader(f))


def to_bool(value):

    return str(value).strip().lower() in {
        "true",
        "1",
        "yes",
    }


def values_for(rows, metric):

    return [
        float(row[metric])
        for row in rows
        if row.get(metric) not in (None, "")
    ]


def mean_std(values):

    if not values:
        return None, None

    return (
        mean(values),
        stdev(values) if len(values) > 1 else 0.0,
    )


def has_mixture_metrics(rows):

    return any(
        row.get("local_mixture_mean_shift") not in (None, "")
        for row in rows
    )


def choose_metrics(use_mixture):
    """跨 I 比较必须使用同一类指标，避免不同 I 口径不一致。"""

    if use_mixture:

        return {
            "source": "mixture",
            "local_mean": "local_mixture_mean_shift",
            "aggregation_mean": "aggregation_mixture_mean_shift",
            "mean_ratio": "mixture_mean_shift_ratio",
            "local_covariance": "local_mixture_covariance_shift",
            "aggregation_covariance": (
                "aggregation_mixture_covariance_shift"
            ),
            "covariance_ratio": "mixture_covariance_shift_ratio",
        }

    return {
        "source": "per_client",
        "local_mean": "local_mean_shift",
        "aggregation_mean": "aggregation_mean_shift",
        "mean_ratio": "mean_shift_ratio",
        "local_covariance": "local_covariance_shift",
        "aggregation_covariance": "aggregation_covariance_shift",
        "covariance_ratio": "covariance_shift_ratio",
    }


def summarize_study(interval, rows, use_mixture):

    metrics = choose_metrics(use_mixture)

    grouped = defaultdict(list)

    for row in rows:

        grouped[float(row["alpha"])].append(row)

    results = []

    for alpha, alpha_rows in sorted(grouped.items()):

        aggregation_rows = [
            row for row in alpha_rows
            if to_bool(row["aggregated"])
        ]

        non_aggregation_rows = [
            row for row in alpha_rows
            if not to_bool(row["aggregated"])
        ]

        # I=1 没有非聚合轮，用全部轮的本地训练变化作基线。
        local_baseline_rows = (
            non_aggregation_rows
            if non_aggregation_rows
            else alpha_rows
        )

        local_mean, local_mean_std = mean_std(
            values_for(
                local_baseline_rows,
                metrics["local_mean"],
            )
        )

        aggregation_mean, aggregation_mean_std = mean_std(
            values_for(
                aggregation_rows,
                metrics["aggregation_mean"],
            )
        )

        mean_ratio, mean_ratio_std = mean_std(
            values_for(
                aggregation_rows,
                metrics["mean_ratio"],
            )
        )

        local_covariance, local_covariance_std = mean_std(
            values_for(
                local_baseline_rows,
                metrics["local_covariance"],
            )
        )

        (
            aggregation_covariance,
            aggregation_covariance_std,
        ) = mean_std(
            values_for(
                aggregation_rows,
                metrics["aggregation_covariance"],
            )
        )

        covariance_ratio, covariance_ratio_std = mean_std(
            values_for(
                aggregation_rows,
                metrics["covariance_ratio"],
            )
        )

        (
            local_on_aggregation_mean,
            local_on_aggregation_mean_std,
        ) = mean_std(
            values_for(
                aggregation_rows,
                metrics["local_mean"],
            )
        )

        (
            local_on_nonaggregation_mean,
            local_on_nonaggregation_mean_std,
        ) = mean_std(
            values_for(
                non_aggregation_rows,
                metrics["local_mean"],
            )
        )

        (
            local_on_aggregation_covariance,
            local_on_aggregation_covariance_std,
        ) = mean_std(
            values_for(
                aggregation_rows,
                metrics["local_covariance"],
            )
        )

        (
            local_on_nonaggregation_covariance,
            local_on_nonaggregation_covariance_std,
        ) = mean_std(
            values_for(
                non_aggregation_rows,
                metrics["local_covariance"],
            )
        )

        results.append({
            "interval": interval,
            "alpha": alpha,
            "metric_source": metrics["source"],
            "num_seeds": len({
                row["seed"]
                for row in alpha_rows
            }),
            "num_non_aggregation_rounds": len(
                non_aggregation_rows
            ),
            "num_aggregation_rounds": len(
                aggregation_rows
            ),

            "local_mean_shift_mean": local_mean,
            "local_mean_shift_std": local_mean_std,
            "aggregation_mean_shift_mean": aggregation_mean,
            "aggregation_mean_shift_std": (
                aggregation_mean_std
            ),
            "mean_shift_ratio_mean": mean_ratio,
            "mean_shift_ratio_std": mean_ratio_std,

            "local_covariance_shift_mean": local_covariance,
            "local_covariance_shift_std": (
                local_covariance_std
            ),
            "aggregation_covariance_shift_mean": (
                aggregation_covariance
            ),
            "aggregation_covariance_shift_std": (
                aggregation_covariance_std
            ),
            "covariance_shift_ratio_mean": covariance_ratio,
            "covariance_shift_ratio_std": (
                covariance_ratio_std
            ),

            "local_on_aggregation_mean_shift_mean": (
                local_on_aggregation_mean
            ),
            "local_on_aggregation_mean_shift_std": (
                local_on_aggregation_mean_std
            ),
            "local_on_nonaggregation_mean_shift_mean": (
                local_on_nonaggregation_mean
            ),
            "local_on_nonaggregation_mean_shift_std": (
                local_on_nonaggregation_mean_std
            ),

            "local_on_aggregation_covariance_shift_mean": (
                local_on_aggregation_covariance
            ),
            "local_on_aggregation_covariance_shift_std": (
                local_on_aggregation_covariance_std
            ),
            "local_on_nonaggregation_covariance_shift_mean": (
                local_on_nonaggregation_covariance
            ),
            "local_on_nonaggregation_covariance_shift_std": (
                local_on_nonaggregation_covariance_std
            ),
        })

    return results


def discover_studies(root):

    studies = []

    for path in sorted(Path(root).glob("I=*")):

        if not path.is_dir():
            continue

        try:
            interval = int(path.name.split("=", 1)[1])
        except (IndexError, ValueError):
            continue

        round_changes_path = (
            path / "summary" / "round_change_comparison.csv"
        )

        if not round_changes_path.exists():

            print(
                f"Skipping {path}: missing "
                f"summary/round_change_comparison.csv; "
                f"run summarize_heterogeneity first."
            )
            continue

        studies.append((interval, round_changes_path))

    studies.sort(key=lambda item: item[0])

    return studies


def write_csv(path, rows, fieldnames):

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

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


def plot_comparison(rows, output_dir):

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    alphas = sorted({
        row["alpha"]
        for row in rows
    })

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(13, 10),
    )

    axes = axes.flatten()

    def plot_pair(
        ax,
        local_key,
        aggregation_key,
        title,
        ylabel,
    ):

        for index, alpha in enumerate(alphas):

            color = plt.cm.tab10(index % 10)

            alpha_rows = [
                row for row in rows
                if row["alpha"] == alpha
            ]

            rounds = [
                row["interval"]
                for row in alpha_rows
            ]

            local_values = [
                row[local_key]
                for row in alpha_rows
            ]

            aggregation_values = [
                row[aggregation_key]
                for row in alpha_rows
            ]

            if all(value is not None for value in local_values):

                ax.plot(
                    rounds,
                    local_values,
                    marker="o",
                    linewidth=1.8,
                    color=color,
                    label=f"α={alpha:g} local",
                )

            if all(value is not None for value in aggregation_values):

                ax.plot(
                    rounds,
                    aggregation_values,
                    marker="s",
                    linestyle="--",
                    linewidth=1.8,
                    color=color,
                    label=f"α={alpha:g} aggregation",
                )

        ax.set_xlabel("Aggregation Interval I")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    plot_pair(
        axes[0],
        "local_mean_shift_mean",
        "aggregation_mean_shift_mean",
        "Mean Shift: Local Training vs Aggregation",
        "Mean Shift",
    )

    plot_pair(
        axes[1],
        "local_covariance_shift_mean",
        "aggregation_covariance_shift_mean",
        "Covariance Shift: Local Training vs Aggregation",
        "Covariance Shift",
    )

    for index, alpha in enumerate(alphas):

        color = plt.cm.tab10(index % 10)

        alpha_rows = [
            row for row in rows
            if row["alpha"] == alpha
        ]

        rounds = [
            row["interval"]
            for row in alpha_rows
        ]

        ratios = [
            row["mean_shift_ratio_mean"]
            for row in alpha_rows
        ]

        if all(value is not None for value in ratios):

            axes[2].plot(
                rounds,
                ratios,
                marker="o",
                linewidth=1.8,
                color=color,
                label=f"α={alpha:g}",
            )

    axes[2].axhline(
        1.0,
        color="black",
        linestyle="--",
        linewidth=1.0,
        alpha=0.6,
    )
    axes[2].set_xlabel("Aggregation Interval I")
    axes[2].set_ylabel("Aggregation / Local")
    axes[2].set_title("Mean Shift Ratio")
    axes[2].legend(fontsize=8)
    axes[2].grid(True, alpha=0.3)

    for index, alpha in enumerate(alphas):

        color = plt.cm.tab10(index % 10)

        alpha_rows = [
            row for row in rows
            if row["alpha"] == alpha
        ]

        rounds = [
            row["interval"]
            for row in alpha_rows
        ]

        on_aggregation = [
            row["local_on_aggregation_mean_shift_mean"]
            for row in alpha_rows
        ]

        on_nonaggregation = [
            row["local_on_nonaggregation_mean_shift_mean"]
            for row in alpha_rows
        ]

        if all(value is not None for value in on_aggregation):

            axes[3].plot(
                rounds,
                on_aggregation,
                marker="s",
                linestyle="--",
                linewidth=1.8,
                color=color,
                label=f"α={alpha:g} in aggregation rounds",
            )

        if all(value is not None for value in on_nonaggregation):

            axes[3].plot(
                rounds,
                on_nonaggregation,
                marker="o",
                linewidth=1.8,
                color=color,
                label=f"α={alpha:g} in non-aggregation rounds",
            )

    axes[3].set_xlabel("Aggregation Interval I")
    axes[3].set_ylabel("Mean Shift")
    axes[3].set_title("Local Training Drift by Round Type")
    axes[3].legend(fontsize=8)
    axes[3].grid(True, alpha=0.3)

    metric_source = rows[0].get(
        "metric_source",
        "unknown",
    )

    fig.suptitle(
        "Aggregation Interval vs Representation Drift "
        f"({metric_source})"
    )
    fig.tight_layout()

    for suffix in ("png", "pdf"):

        fig.savefig(
            output_dir / f"interval_comparison.{suffix}",
            dpi=300,
            bbox_inches="tight",
        )

    plt.close(fig)


def compare_intervals(root, output_dir):

    studies = discover_studies(root)

    if not studies:

        print(
            "No valid I=* studies found. Expected "
            "outputs/I=*/summary/round_change_comparison.csv."
        )
        return []

    study_data = []

    for interval, path in studies:

        print(f"Reading I={interval}: {path}")

        study_data.append(
            (interval, read_csv(path))
        )

    use_mixture = all(
        has_mixture_metrics(rows)
        for _, rows in study_data
    )

    if not use_mixture:

        print(
            "Warning: some studies lack mixture metrics; "
            "using per-client metrics for all studies."
        )

    all_rows = []

    for interval, rows in study_data:

        all_rows.extend(
            summarize_study(
                interval,
                rows,
                use_mixture,
            )
        )

    all_rows.sort(
        key=lambda row: (
            row["alpha"],
            row["interval"],
        )
    )

    output_dir = Path(output_dir)

    write_csv(
        output_dir / "interval_comparison.csv",
        all_rows,
        COMPARISON_FIELDS,
    )

    plot_comparison(all_rows, output_dir / "plots")

    print("=" * 60)
    print("Interval comparison completed.")
    print(f"Studies          : {len(studies)}")
    print(f"Comparison rows  : {len(all_rows)}")
    print(f"Output directory : {output_dir}")
    print("=" * 60)

    return all_rows


def main():

    parser = argparse.ArgumentParser(
        description=(
            "Compare local and aggregation representation "
            "drift across aggregation intervals."
        )
    )

    parser.add_argument(
        "--root",
        type=str,
        default="outputs",
        help="包含 I=* 实验目录的根目录。",
    )

    parser.add_argument(
        "--output",
        type=str,
        default="outputs/interval_comparison",
        help="比较结果输出目录。",
    )

    args = parser.parse_args()

    compare_intervals(args.root, args.output)


if __name__ == "__main__":
    main()
