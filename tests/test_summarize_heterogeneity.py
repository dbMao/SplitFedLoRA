import csv
import json

import pytest

from experiments.summarize_heterogeneity import (
    matrix_off_diagonal_mean,
    extract_phase_metrics,
    aggregate_metrics,
    summarize_study,
)


def make_phase_data():
    return {
        "representation": {
            "mean_l2_distance": [
                [0.0, 0.2],
                [0.2, 0.0],
            ],
            "covariance_frobenius_distance": [
                [0.0, 0.4],
                [0.4, 0.0],
            ],
        },
        "gradient": {
            "gradient_norms": [2.0, 4.0],
            "cosine_similarity": [
                [1.0, 0.8],
                [0.8, 1.0],
            ],
            "gradient_consistency_error": 0.01,
        },
    }


def make_record(round_id=1):
    phase_data = make_phase_data()

    return {
        "round": round_id,
        "completed": True,
        "training": {
            "mean_loss": 0.5,
        },
        "evaluation": {
            "test_loss": 0.4,
            "test_accuracy": 0.9,
        },
        "trajectory": {
            "previous_aggregated": None,
            "server_update_norm": 0.01,
            "server_update_similarity": 0.9,
            "post_to_next_pre_similarity": 0.8,
        },
        "diagnostics": {
            "round_start": phase_data,
            "pre_aggregation": phase_data,
            "post_aggregation": phase_data,
            "local_training_change": {
                "mean_shift": [0.05, 0.06],
                "variance_shift": [0.07, 0.08],
                "covariance_shift": [0.09, 0.10],
                "gradient_shift": [0.005, 0.006],
                "gradient_direction_similarity": [0.995, 0.994],
                "gradient_norm_change": [-0.05, -0.06],
                "gradient_cosine_change": [
                    [0.0, -0.02],
                    [-0.02, 0.0],
                ],
                "pairwise_mean_distance_change": [
                    [0.0, 0.01],
                    [0.01, 0.0],
                ],
                "pairwise_covariance_distance_change": [
                    [0.0, 0.02],
                    [0.02, 0.0],
                ],
                "mixture_mean_shift": 0.04,
                "mixture_variance_shift": 0.05,
                "mixture_covariance_shift": 0.06,
                "mixture_mean_relative_shift": 0.01,
                "mixture_variance_relative_shift": 0.02,
                "mixture_covariance_relative_shift": 0.03,
            },
            "aggregation_change": {
                "mean_shift": [0.1, 0.2],
                "variance_shift": [0.2, 0.3],
                "covariance_shift": [0.3, 0.4],
                "gradient_shift": [0.01, 0.02],
                "gradient_direction_similarity": [0.99, 0.98],
                "gradient_norm_change": [-0.1, -0.2],
                "gradient_cosine_change": [
                    [0.0, -0.05],
                    [-0.05, 0.0],
                ],
                "pairwise_mean_distance_change": [
                    [0.0, 0.03],
                    [0.03, 0.0],
                ],
                "pairwise_covariance_distance_change": [
                    [0.0, 0.04],
                    [0.04, 0.0],
                ],
                "mixture_mean_shift": 0.08,
                "mixture_variance_shift": 0.09,
                "mixture_covariance_shift": 0.10,
                "mixture_mean_relative_shift": 0.02,
                "mixture_variance_relative_shift": 0.03,
                "mixture_covariance_relative_shift": 0.04,
            },
        },
    }


def write_experiment(root, alpha, seed, record):
    directory = root / f"alpha_{alpha}" / f"seed_{seed}"
    directory.mkdir(parents=True)

    file_path = directory / "diagnostics.jsonl"

    with file_path.open("w", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


def write_study_metadata(
    root,
    alphas,
    seeds,
    num_rounds,
    patience=None,
    aggregation_interval=None,
):
    metadata = {
        "heterogeneity_levels": alphas,
        "seeds": seeds,
        "num_rounds": num_rounds,
    }

    if patience is not None:
        metadata["patience"] = patience

    if aggregation_interval is not None:
        metadata["aggregation_interval"] = aggregation_interval

    (root / "study_metadata.json").write_text(
        json.dumps(metadata),
        encoding="utf-8",
    )


def write_experiment_records(root, alpha, seed, records):
    directory = root / f"alpha_{alpha}" / f"seed_{seed}"
    directory.mkdir(parents=True)

    file_path = directory / "diagnostics.jsonl"

    with file_path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record) + "\n")


def test_matrix_off_diagonal_mean():
    matrix = [
        [1.0, 0.8, 0.6],
        [0.8, 1.0, 0.4],
        [0.6, 0.4, 1.0],
    ]

    result = matrix_off_diagonal_mean(matrix, "test")

    assert result == pytest.approx(0.6)


def test_extract_phase_metrics():
    result = extract_phase_metrics(make_phase_data(), "test")

    assert result["mean_distance"] == pytest.approx(0.2)
    assert result["covariance_distance"] == pytest.approx(0.4)
    assert result["gradient_cosine"] == pytest.approx(0.8)
    assert result["gradient_norm"] == pytest.approx(3.0)
    assert result["gradient_consistency_error"] == pytest.approx(0.01)


def test_aggregate_metrics():
    rows = []

    for seed, value in [(123, 0.8), (456, 0.9), (789, 1.0)]:
        rows.append({
            "alpha": 0.5,
            "seed": seed,
            "round": 1,
            "phase": "round_start",
            "mean_distance": value,
            "covariance_distance": 0.4,
            "gradient_cosine": 0.9,
            "gradient_norm": 1.0,
            "gradient_consistency_error": 0.01,
        })

    result = aggregate_metrics(
        rows,
        expected_seeds=[123, 456, 789],
    )

    assert len(result) == 1
    assert result[0]["num_seeds"] == 3
    assert result[0]["mean_distance_mean"] == pytest.approx(0.9)
    assert result[0]["mean_distance_std"] == pytest.approx(0.1)


def test_summarize_study_outputs(tmp_path):
    write_study_metadata(
        tmp_path,
        alphas=[0.0],
        seeds=[123, 456],
        num_rounds=1,
    )

    for seed in [123, 456]:
        write_experiment(
            tmp_path,
            alpha=0.0,
            seed=seed,
            record=make_record(),
        )

    summarize_study(tmp_path)

    per_seed = tmp_path / "summary" / "per_seed_metrics.csv"
    aggregated = tmp_path / "summary" / "aggregated_metrics.csv"
    effects = tmp_path / "summary" / "aggregation_effects.csv"
    per_seed_training_metrics=tmp_path / "summary" / "per_seed_training_metrics.csv"
    aggregated_training_metrics=tmp_path / "summary" / "aggregated_training_metrics.csv"
   
    assert per_seed.exists()
    assert aggregated.exists()
    assert effects.exists()
    assert per_seed_training_metrics.exists()
    assert aggregated_training_metrics.exists()
     
    with per_seed.open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))

    assert len(rows) == 6

    with aggregated.open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))

    assert len(rows) == 3
    assert all(int(row["num_seeds"]) == 2 for row in rows)

    with effects.open(encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        fieldnames = set(reader.fieldnames)
        rows = list(reader)

    assert len(rows) == 2

    assert {
        "server_update_norm",
        "server_update_similarity",
        "post_to_next_pre_similarity",
    } <= fieldnames
    with (
        tmp_path / "summary" / "per_seed_training_metrics.csv"
    ).open(encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        training_fieldnames = set(reader.fieldnames)
        rows = list(reader)

    assert len(rows) == 2

    assert {
        "test_loss",
        "test_accuracy",
    } <= training_fieldnames

    with (
        tmp_path / "summary" / "aggregated_training_metrics.csv"
    ).open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))

    assert len(rows) == 1
    assert int(rows[0]["num_seeds"]) == 2
    assert float(rows[0]["mean_loss_mean"]) == pytest.approx(0.5)

    assert float(rows[0]["test_loss_mean"]) == pytest.approx(0.4)

    assert float(rows[0]["test_accuracy_mean"]) == pytest.approx(0.9)

def test_summarize_study_missing_directory(tmp_path):
    missing = tmp_path / "missing"

    with pytest.raises(FileNotFoundError):
        summarize_study(missing)


def test_summarize_study_no_diagnostics(tmp_path):
    write_study_metadata(
        tmp_path,
        alphas=[0.0],
        seeds=[123],
        num_rounds=1,
    )

    with pytest.raises(ValueError):
        summarize_study(tmp_path)


def test_summarize_study_missing_metadata(tmp_path):
    with pytest.raises(FileNotFoundError):
        summarize_study(tmp_path)


def test_summarize_study_allows_early_stopped_runs(tmp_path):
    write_study_metadata(
        tmp_path,
        alphas=[0.0],
        seeds=[123, 456],
        num_rounds=3,
        patience=2,
    )

    write_experiment_records(
        tmp_path,
        alpha=0.0,
        seed=123,
        records=[
            make_record(round_id=1),
            make_record(round_id=2),
        ],
    )

    write_experiment_records(
        tmp_path,
        alpha=0.0,
        seed=456,
        records=[
            make_record(round_id=1),
            make_record(round_id=2),
            make_record(round_id=3),
        ],
    )

    summarize_study(tmp_path)

    with (
        tmp_path / "summary" / "aggregated_metrics.csv"
    ).open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))

    # Round 1/2 两个 seed，Round 3 只有一个 seed
    assert len(rows) == 9

    by_round = {}

    for row in rows:
        by_round.setdefault(
            int(row["round"]),
            set(),
        ).add(int(row["num_seeds"]))

    assert by_round[1] == {2}
    assert by_round[2] == {2}
    assert by_round[3] == {1}


def test_summarize_study_marks_aggregation_rounds(tmp_path):

    write_study_metadata(
        tmp_path,
        alphas=[0.0],
        seeds=[123],
        num_rounds=2,
        aggregation_interval=2,
    )

    record_1 = make_record(round_id=1)
    record_1["diagnostics"]["aggregated"] = False

    record_2 = make_record(round_id=2)
    record_2["diagnostics"]["aggregated"] = True

    write_experiment_records(
        tmp_path,
        alpha=0.0,
        seed=123,
        records=[record_1, record_2],
    )

    summarize_study(tmp_path)

    with (
        tmp_path / "summary" / "aggregation_effects.csv"
    ).open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))

    by_round = {
        int(row["round"]): row["aggregated"]
        for row in rows
    }

    assert by_round[1] == "False"
    assert by_round[2] == "True"

    with (
        tmp_path / "summary" / "summary_report.json"
    ).open(encoding="utf-8") as f:
        report = json.load(f)

    assert report["aggregation_interval"] == 2


def test_summarize_study_writes_change_comparison(tmp_path):

    write_study_metadata(
        tmp_path,
        alphas=[0.0],
        seeds=[123],
        num_rounds=2,
        aggregation_interval=2,
    )

    record_1 = make_record(round_id=1)
    record_1["diagnostics"]["aggregated"] = False

    record_2 = make_record(round_id=2)
    record_2["diagnostics"]["aggregated"] = True

    write_experiment_records(
        tmp_path,
        alpha=0.0,
        seed=123,
        records=[record_1, record_2],
    )

    summarize_study(tmp_path)

    with (
        tmp_path / "summary" / "round_change_comparison.csv"
    ).open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))

    by_round = {
        int(row["round"]): row
        for row in rows
    }

    assert by_round[1]["aggregated"] == "False"
    assert by_round[1]["aggregation_mean_shift"] == ""
    assert float(by_round[1]["local_mean_shift"]) == pytest.approx(
        0.055
    )

    assert by_round[2]["aggregated"] == "True"
    assert float(
        by_round[2]["aggregation_mean_shift"]
    ) == pytest.approx(0.15)
    assert float(
        by_round[2]["local_mean_shift"]
    ) == pytest.approx(0.055)
    assert float(
        by_round[2]["mean_shift_ratio"]
    ) == pytest.approx(0.15 / 0.055)
    assert float(
        by_round[2]["mixture_mean_shift_ratio"]
    ) == pytest.approx(0.08 / 0.04)

    with (
        tmp_path / "summary" / "aggregated_change_comparison.csv"
    ).open(encoding="utf-8-sig") as f:
        comparison_rows = list(csv.DictReader(f))

    by_aggregated = {
        row["aggregated"]: row
        for row in comparison_rows
    }

    assert by_aggregated["False"][
        "aggregation_mean_shift_mean"
    ] == ""

    assert float(
        by_aggregated["False"]["local_mean_shift_mean"]
    ) == pytest.approx(0.055)

    assert float(
        by_aggregated["True"]["aggregation_mean_shift_mean"]
    ) == pytest.approx(0.15)

    with (
        tmp_path / "summary" / "summary_report.json"
    ).open(encoding="utf-8") as f:
        report = json.load(f)

    assert report["num_round_change_records"] == 2
    assert report["num_change_comparison_records"] == 2


def test_summarize_study_rejects_round_gaps(tmp_path):
    write_study_metadata(
        tmp_path,
        alphas=[0.0],
        seeds=[123],
        num_rounds=3,
        patience=2,
    )

    write_experiment_records(
        tmp_path,
        alpha=0.0,
        seed=123,
        records=[
            make_record(round_id=1),
            make_record(round_id=3),
        ],
    )

    with pytest.raises(ValueError):
        summarize_study(tmp_path)

