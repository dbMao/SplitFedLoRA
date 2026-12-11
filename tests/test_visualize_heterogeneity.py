import csv
from pathlib import Path

import pytest

from experiments.visualize_heterogeneity import (
    aggregate_effects_by_seed,
    visualize_heterogeneity,
)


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

EFFECT_METRICS = [
    "mean_shift",
    "covariance_shift",
    "gradient_shift",
    "gradient_direction_similarity",
    "gradient_norm_change",
    "gradient_cosine_change",
    "pairwise_mean_distance_change",
    "pairwise_covariance_distance_change",
]


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(rows[0].keys()),
        )
        writer.writeheader()
        writer.writerows(rows)


def create_test_study(root):
    """
    Create a minimal but complete two-alpha,
    two-seed heterogeneity study.
    """

    # --------------------------------------------------------
    # aggregated_metrics.csv
    # --------------------------------------------------------

    metric_rows = []

    for alpha in [0.0, 0.6]:
        for seed in [123, 456]:
            for round_id in [1, 2]:
                for phase_id, phase in enumerate(PHASES):

                    row = {
                        "alpha": alpha,
                        "seed": seed,
                        "round": round_id,
                        "phase": phase,
                        "num_seeds": 2,
                    }

                    for metric_id, metric in enumerate(METRICS):
                        value = (
                            alpha
                            + seed / 1000
                            + round_id / 10
                            + phase_id / 100
                            + metric_id
                        )

                        row[f"{metric}_mean"] = value
                        row[f"{metric}_std"] = 0.1

                    metric_rows.append(row)

    write_csv(
        root / "aggregated_metrics.csv",
        metric_rows,
    )

    # --------------------------------------------------------
    # aggregation_effects.csv
    # --------------------------------------------------------

    effect_rows = []

    for alpha in [0.0, 0.6]:
        for seed in [123, 456]:
            for round_id in [1, 2]:

                row = {
                    "alpha": alpha,
                    "seed": seed,
                    "round": round_id,
                }

                for metric_id, metric in enumerate(EFFECT_METRICS):
                    row[metric] = (
                        alpha
                        + seed / 1000
                        + round_id / 10
                        + metric_id
                    )

                effect_rows.append(row)

    write_csv(
        root / "aggregation_effects.csv",
        effect_rows,
    )

    # --------------------------------------------------------
    # aggregated_training_metrics.csv
    # --------------------------------------------------------

    training_rows = []

    for alpha in [0.0, 0.6]:
        for round_id in [1, 2]:

            training_rows.append({
                "alpha": alpha,
                "round": round_id,
                "num_seeds": 2,
                "mean_loss_mean": 1.0 + alpha + round_id / 10,
                "mean_loss_std": 0.05,
            })

    write_csv(
        root / "aggregated_training_metrics.csv",
        training_rows,
    )


# ============================================================
# Test 1: Complete visualization pipeline
# ============================================================

def test_visualization_generates_all_figures(tmp_path):

    create_test_study(tmp_path)

    visualize_heterogeneity(
        tmp_path,
        alpha_for_timeseries=0.6,
    )

    plots_dir = tmp_path / "plots"

    assert plots_dir.exists()

    png_files = list(plots_dir.glob("*.png"))
    pdf_files = list(plots_dir.glob("*.pdf"))

    assert len(png_files) == 10
    assert len(pdf_files) == 10

    expected_names = [
        "01_mean_distance_vs_alpha",
        "02_covariance_distance_vs_alpha",
        "03_gradient_cosine_vs_alpha",
        "04_gradient_norm_vs_alpha",
        "05_gradient_cosine_vs_round",
        "06_mean_distance_vs_round",
        "07a_aggregation_mean_distance",
        "07b_aggregation_covariance_distance",
        "07c_aggregation_gradient_cosine",
        "08_training_loss_vs_alpha",
    ]

    for name in expected_names:
        assert (plots_dir / f"{name}.png").exists()
        assert (plots_dir / f"{name}.pdf").exists()


# ============================================================
# Test 2: Aggregation effect statistics
# ============================================================

def test_aggregation_effects_average_rounds_before_seeds():

    rows = [
        {
            "alpha": 0.6,
            "seed": 123,
            "round": 1,
            "pairwise_mean_distance_change": 1.0,
            "pairwise_covariance_distance_change": 2.0,
            "gradient_cosine_change": -0.1,
            "mean_shift": 1.0,
            "covariance_shift": 2.0,
            "gradient_shift": 3.0,
            "gradient_direction_similarity": 0.8,
            "gradient_norm_change": 0.2,
        },
        {
            "alpha": 0.6,
            "seed": 123,
            "round": 2,
            "pairwise_mean_distance_change": 3.0,
            "pairwise_covariance_distance_change": 4.0,
            "gradient_cosine_change": -0.3,
            "mean_shift": 3.0,
            "covariance_shift": 4.0,
            "gradient_shift": 5.0,
            "gradient_direction_similarity": 0.6,
            "gradient_norm_change": 0.4,
        },
        {
            "alpha": 0.6,
            "seed": 456,
            "round": 1,
            "pairwise_mean_distance_change": 5.0,
            "pairwise_covariance_distance_change": 6.0,
            "gradient_cosine_change": -0.5,
            "mean_shift": 5.0,
            "covariance_shift": 6.0,
            "gradient_shift": 7.0,
            "gradient_direction_similarity": 0.4,
            "gradient_norm_change": 0.6,
        },
        {
            "alpha": 0.6,
            "seed": 456,
            "round": 2,
            "pairwise_mean_distance_change": 7.0,
            "pairwise_covariance_distance_change": 8.0,
            "gradient_cosine_change": -0.7,
            "mean_shift": 7.0,
            "covariance_shift": 8.0,
            "gradient_shift": 9.0,
            "gradient_direction_similarity": 0.2,
            "gradient_norm_change": 0.8,
        },
    ]

    summary = aggregate_effects_by_seed(rows)

    assert len(summary) == 1

    result = summary[0]

    assert result["alpha"] == 0.6
    assert result["num_seeds"] == 2

    # Seed 123 average: (1 + 3) / 2 = 2
    # Seed 456 average: (5 + 7) / 2 = 6
    # Cross-seed mean: (2 + 6) / 2 = 4

    assert result["pairwise_mean_distance_change_mean"] == pytest.approx(4.0)

    # Sample standard deviation of [2, 6] is sqrt(8).
    assert result["pairwise_mean_distance_change_std"] == pytest.approx(
        8 ** 0.5
    )

    # Gradient cosine change:
    # Seed 123 average = -0.2
    # Seed 456 average = -0.6
    # Cross-seed mean = -0.4

    assert result["gradient_cosine_change_mean"] == pytest.approx(-0.4)


# ============================================================
# Test 3: Missing input file
# ============================================================

def test_visualization_raises_when_input_file_missing(tmp_path):

    with pytest.raises(FileNotFoundError):
        visualize_heterogeneity(tmp_path)


# ============================================================
# Test 4: Invalid aggregated metrics schema
# ============================================================

def test_visualization_rejects_invalid_metric_columns(tmp_path):

    write_csv(
        tmp_path / "aggregated_metrics.csv",
        [
            {
                "alpha": 0.0,
                "round": 1,
                "phase": "post_aggregation",
                "num_seeds": 1,
            }
        ],
    )

    with pytest.raises(ValueError, match="Missing columns"):
        visualize_heterogeneity(tmp_path)


# ============================================================
# Test 5: Invalid standard deviation
# ============================================================

def test_visualization_rejects_negative_std(tmp_path):

    create_test_study(tmp_path)

    path = tmp_path / "aggregated_metrics.csv"

    with path.open(
        "r",
        newline="",
        encoding="utf-8",
    ) as f:
        rows = list(csv.DictReader(f))

    rows[0]["mean_distance_std"] = -0.1

    write_csv(path, rows)

    with pytest.raises(ValueError, match="Negative standard deviation"):
        visualize_heterogeneity(tmp_path)