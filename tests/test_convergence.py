import pytest

from metrics.convergence import ConvergenceTracker


def test_convergence_requires_valid_patience():

    for patience in [0, -1, 1.5, True]:

        with pytest.raises(ValueError):
            ConvergenceTracker(patience=patience)


def test_convergence_requires_valid_min_delta():

    for min_delta in [-0.1, float("inf"), float("nan")]:

        with pytest.raises(ValueError):
            ConvergenceTracker(
                patience=1,
                min_delta=min_delta,
            )


def test_convergence_stops_after_patience_bad_rounds():

    tracker = ConvergenceTracker(
        patience=2,
        min_delta=0.0,
    )

    # 持续改善
    assert tracker.update(1.0) is False
    assert tracker.update(0.9) is False
    assert tracker.update(0.8) is False

    # 连续两轮没有改善
    assert tracker.update(0.85) is False
    assert tracker.update(0.9) is True

    assert tracker.best_loss == pytest.approx(0.8)
    assert tracker.rounds_without_improvement == 2


def test_convergence_improvement_resets_counter():

    tracker = ConvergenceTracker(
        patience=2,
        min_delta=0.0,
    )

    assert tracker.update(1.0) is False

    # 一轮未改善
    assert tracker.update(1.1) is False
    assert tracker.rounds_without_improvement == 1

    # 再次改善，计数器重置
    assert tracker.update(0.9) is False
    assert tracker.rounds_without_improvement == 0

    # 需要重新累计两轮未改善
    assert tracker.update(0.95) is False
    assert tracker.update(0.96) is True


def test_convergence_min_delta_requires_large_enough_drop():

    tracker = ConvergenceTracker(
        patience=1,
        min_delta=0.1,
    )

    assert tracker.update(1.0) is False

    # 只下降 0.05，不算有效改善
    assert tracker.update(0.95) is True

    assert tracker.best_loss == pytest.approx(1.0)
