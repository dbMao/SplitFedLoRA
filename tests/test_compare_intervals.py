import csv
from pathlib import Path

from experiments.compare_intervals import compare_intervals


FIELDS = [
    "alpha",
    "seed",
    "round",
    "aggregated",
    "local_mixture_mean_shift",
    "aggregation_mixture_mean_shift",
    "mixture_mean_shift_ratio",
    "local_mixture_covariance_shift",
    "aggregation_mixture_covariance_shift",
    "mixture_covariance_shift_ratio",
]


def write_round_changes(root, interval, rows):

    path = (
        Path(root)
        / f"I={interval}"
        / "summary"
        / "round_change_comparison.csv"
    )

    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=FIELDS,
        )

        writer.writeheader()
        writer.writerows(rows)


def make_aggregation_row(round_id, local, aggregation):

    return {
        "alpha": 0.0,
        "seed": 123,
        "round": round_id,
        "aggregated": True,
        "local_mixture_mean_shift": local,
        "aggregation_mixture_mean_shift": aggregation,
        "mixture_mean_shift_ratio": aggregation / local,
        "local_mixture_covariance_shift": local * 10,
        "aggregation_mixture_covariance_shift": (
            aggregation * 10
        ),
        "mixture_covariance_shift_ratio": aggregation / local,
    }


def make_non_aggregation_row(round_id, local):

    return {
        "alpha": 0.0,
        "seed": 123,
        "round": round_id,
        "aggregated": False,
        "local_mixture_mean_shift": local,
        "aggregation_mixture_mean_shift": "",
        "mixture_mean_shift_ratio": "",
        "local_mixture_covariance_shift": local * 10,
        "aggregation_mixture_covariance_shift": "",
        "mixture_covariance_shift_ratio": "",
    }


def test_compare_intervals(tmp_path):

    write_round_changes(
        tmp_path,
        interval=1,
        rows=[
            make_aggregation_row(1, 0.10, 0.20),
            make_aggregation_row(2, 0.10, 0.20),
        ],
    )

    write_round_changes(
        tmp_path,
        interval=5,
        rows=[
            make_non_aggregation_row(1, 0.12),
            make_non_aggregation_row(2, 0.12),
            make_non_aggregation_row(3, 0.12),
            make_non_aggregation_row(4, 0.12),
            make_aggregation_row(5, 0.11, 0.30),
        ],
    )

    output_dir = tmp_path / "comparison"

    rows = compare_intervals(
        root=tmp_path,
        output_dir=output_dir,
    )

    assert len(rows) == 2

    assert all(
        row["metric_source"] == "mixture"
        for row in rows
    )

    by_interval = {
        row["interval"]: row
        for row in rows
    }

    assert by_interval[1]["local_mean_shift_mean"] == 0.1
    assert by_interval[1]["aggregation_mean_shift_mean"] == 0.2
    assert by_interval[1]["mean_shift_ratio_mean"] == 2.0
    assert (
        by_interval[1]["num_non_aggregation_rounds"] == 0
    )

    assert by_interval[5]["local_mean_shift_mean"] == 0.12
    assert by_interval[5]["aggregation_mean_shift_mean"] == 0.3
    assert by_interval[5]["mean_shift_ratio_mean"] == (
        0.3 / 0.11
    )
    assert (
        by_interval[5]["local_on_aggregation_mean_shift_mean"]
        == 0.11
    )
    assert (
        by_interval[5][
            "local_on_nonaggregation_mean_shift_mean"
        ]
        == 0.12
    )
    assert (
        by_interval[5]["num_non_aggregation_rounds"] == 4
    )

    csv_path = output_dir / "interval_comparison.csv"

    assert csv_path.exists()

    with csv_path.open(encoding="utf-8-sig") as f:
        csv_rows = list(csv.DictReader(f))

    assert len(csv_rows) == 2

    assert (
        output_dir / "plots" / "interval_comparison.png"
    ).exists()

    assert (
        output_dir / "plots" / "interval_comparison.pdf"
    ).exists()
