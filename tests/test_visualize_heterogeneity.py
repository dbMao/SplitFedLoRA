import csv
from pathlib import Path

import pytest

from experiments.visualize_heterogeneity import (
    visualize_heterogeneity,
)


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

TRAJECTORY_METRICS = [
    "server_update_norm",
    "server_update_similarity",
    "post_to_next_pre_similarity",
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
    Create a minimal two-alpha, two-seed study.
    """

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

                row["server_update_norm"] = (
                    0.01
                    + round_id / 100
                    + seed / 10000
                )

                row["server_update_similarity"] = (
                    0.9
                    - alpha / 10
                    - round_id / 100
                )

                row["post_to_next_pre_similarity"] = (
                    0.8
                    - alpha / 10
                    - round_id / 100
                )

                effect_rows.append(row)

    write_csv(
        root / "summary" / "aggregation_effects.csv",
        effect_rows,
    )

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
        root / "summary" / "aggregated_training_metrics.csv",
        training_rows,
    )


def test_visualization_generates_four_figures(tmp_path):

    create_test_study(tmp_path)

    visualize_heterogeneity(tmp_path)

    plots_dir = tmp_path / "plots"

    assert plots_dir.exists()

    png_files = list(plots_dir.glob("*.png"))
    pdf_files = list(plots_dir.glob("*.pdf"))

    assert len(png_files) == 4
    assert len(pdf_files) == 4

    expected_names = [
        "01_activation_shift_vs_round",
        "02_server_gradient_change_vs_round",
        "03_trajectory_stability_vs_round",
        "04_training_loss_vs_round",
    ]

    for name in expected_names:
        assert (plots_dir / f"{name}.png").exists()
        assert (plots_dir / f"{name}.pdf").exists()


def create_round_change_comparison(root):
    rows = []

    for alpha in [0.0, 0.6]:
        for seed in [123, 456]:
            for round_id in [1, 2, 3, 4]:

                aggregated = round_id % 2 == 0

                local_mean = 0.1 + alpha + round_id / 10
                local_covariance = 1.0 + alpha + round_id / 10
                local_mixture_mean = 0.05 + alpha + round_id / 20
                local_mixture_covariance = (
                    0.5 + alpha + round_id / 20
                )

                if aggregated:

                    aggregation_mean = local_mean * 1.5
                    aggregation_covariance = (
                        local_covariance * 1.5
                    )
                    aggregation_mixture_mean = (
                        local_mixture_mean * 1.5
                    )
                    aggregation_mixture_covariance = (
                        local_mixture_covariance * 1.5
                    )

                    mean_ratio = 1.5
                    covariance_ratio = 1.5
                    mixture_mean_ratio = 1.5
                    mixture_covariance_ratio = 1.5

                else:

                    aggregation_mean = ""
                    aggregation_covariance = ""
                    aggregation_mixture_mean = ""
                    aggregation_mixture_covariance = ""

                    mean_ratio = ""
                    covariance_ratio = ""
                    mixture_mean_ratio = ""
                    mixture_covariance_ratio = ""

                rows.append({
                    "alpha": alpha,
                    "seed": seed,
                    "round": round_id,
                    "aggregated": aggregated,
                    "previous_aggregated": (
                        round_id == 1 or round_id % 2 == 1
                    ),
                    "local_mean_shift": local_mean,
                    "aggregation_mean_shift": aggregation_mean,
                    "mean_shift_ratio": mean_ratio,
                    "local_covariance_shift": local_covariance,
                    "aggregation_covariance_shift": (
                        aggregation_covariance
                    ),
                    "covariance_shift_ratio": covariance_ratio,
                    "local_mixture_mean_shift": (
                        local_mixture_mean
                    ),
                    "aggregation_mixture_mean_shift": (
                        aggregation_mixture_mean
                    ),
                    "mixture_mean_shift_ratio": (
                        mixture_mean_ratio
                    ),
                    "local_mixture_covariance_shift": (
                        local_mixture_covariance
                    ),
                    "aggregation_mixture_covariance_shift": (
                        aggregation_mixture_covariance
                    ),
                    "mixture_covariance_shift_ratio": (
                        mixture_covariance_ratio
                    ),
                })

    write_csv(
        root / "summary" / "round_change_comparison.csv",
        rows,
    )


def test_visualization_generates_local_vs_aggregation_figures(
    tmp_path,
):

    create_test_study(tmp_path)
    create_round_change_comparison(tmp_path)

    visualize_heterogeneity(tmp_path)

    plots_dir = tmp_path / "plots"

    expected_names = [
        "05_local_vs_aggregation_shift_vs_round",
        "06_change_ratio_vs_round",
        "07_local_shift_by_round_type_mean",
        "08_local_shift_by_round_type_covariance",
    ]

    for name in expected_names:
        assert (plots_dir / f"{name}.png").exists()
        assert (plots_dir / f"{name}.pdf").exists()

    assert len(list(plots_dir.glob("*.png"))) == 8


def test_visualization_removes_stale_figures(tmp_path):

    create_test_study(tmp_path)

    plots_dir = tmp_path / "plots"

    plots_dir.mkdir(parents=True, exist_ok=True)

    stale_path = plots_dir / "99_stale_figure.png"

    stale_path.write_bytes(b"stale")

    visualize_heterogeneity(tmp_path)

    assert not stale_path.exists()

    assert len(list(plots_dir.glob("*.png"))) == 4


def test_visualization_skips_trajectory_panel_when_missing(
    tmp_path,
):

    create_test_study(tmp_path)

    path = (
        tmp_path
        / "summary"
        / "aggregation_effects.csv"
    )

    with path.open(
        "r",
        newline="",
        encoding="utf-8",
    ) as f:
        rows = list(csv.DictReader(f))

    for row in rows:
        for metric in TRAJECTORY_METRICS:
            row.pop(metric, None)

    write_csv(path, rows)

    visualize_heterogeneity(tmp_path)

    plots_dir = tmp_path / "plots"

    assert (
        plots_dir / "01_activation_shift_vs_round.png"
    ).exists()

    assert (
        plots_dir / "02_server_gradient_change_vs_round.png"
    ).exists()

    assert (
        plots_dir / "04_training_loss_vs_round.png"
    ).exists()

    assert not (
        plots_dir / "03_trajectory_stability_vs_round.png"
    ).exists()


def test_visualization_raises_when_input_file_missing(tmp_path):

    with pytest.raises(FileNotFoundError):
        visualize_heterogeneity(tmp_path)
