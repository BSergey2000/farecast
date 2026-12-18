"""Проверки расчёта метрик, которым не нужна сессия Spark."""

import pytest

from src.train import evaluate


def test_metrics_from_sums():
    actual = [10.0, 20.0, 30.0, 40.0]
    predicted = [12.0, 18.0, 33.0, 40.0]
    errors = [p - a for p, a in zip(predicted, actual)]

    metrics = evaluate.metrics_from_sums(
        len(actual),
        sum(actual),
        sum(value * value for value in actual),
        sum(error * error for error in errors),
        sum(abs(error) for error in errors),
    )

    mean = sum(actual) / len(actual)
    variance = sum((value - mean) ** 2 for value in actual)
    assert metrics["rows"] == 4
    assert metrics["rmse"] == pytest.approx((17 / 4) ** 0.5)
    assert metrics["mae"] == pytest.approx(7 / 4)
    assert metrics["r2"] == pytest.approx(1 - 17 / variance)


def test_metrics_without_rows_or_variance():
    assert evaluate.metrics_from_sums(0, 0, 0, 0, 0)["rmse"] is None
    # все значения одинаковые: R² не определён
    assert evaluate.metrics_from_sums(2, 20.0, 200.0, 2.0, 2.0)["r2"] is None


def test_metrics_by_month_add_up():
    rows = [
        {
            "year": 2024,
            "month": 7,
            "rows": 2,
            "sum_y": 30.0,
            "sum_y2": 500.0,
            "sum_se": 4.0,
            "sum_ae": 2.0,
        },
        {
            "year": 2024,
            "month": 8,
            "rows": 2,
            "sum_y": 70.0,
            "sum_y2": 2500.0,
            "sum_se": 9.0,
            "sum_ae": 3.0,
        },
    ]

    metrics = evaluate.summarize(rows)

    assert list(metrics["by_month"]) == ["2024-07", "2024-08"]
    assert metrics["rows"] == 4
    assert metrics["mae"] == pytest.approx(5 / 4)
    assert metrics["by_month"]["2024-07"]["mae"] == pytest.approx(1.0)
