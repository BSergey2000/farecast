"""Оценка моделей на тестовых месяцах: метрики и графики.

Используемые библиотеки: pyspark (Spark MLlib), matplotlib (графики рисуются на драйвере
по небольшой выборке и агрегатам).

Сессия создаётся в src/common/spark.py (create_spark). Где лежат данные — в локальной папке или
в бакете Object Storage (s3a://, endpoint storage.yandexcloud.net), — определяет профиль
в конфиге; код шага от этого не зависит.

Тест — месяцы начиная с split.test_start, на них модели не учились. Для каждой модели считаются
RMSE, MAE и R² на всём тесте и по месяцам. Для сравнения так же оценивается самый простой
прогноз — средняя стоимость маршрута из обучающих месяцев: модель должна быть лучше него.

Результат: models/metrics.json, графики в models/plots/ и отчёт reports/evaluate.json.

Запуск:

    python -m src.train.evaluate                # месяцы из профиля
    python -m src.train.evaluate --env cluster  # весь период, данные в бакете
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
import time
from pathlib import Path

from pyspark.ml import PipelineModel
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from src.common import storage
from src.common.config import Config, Month, add_common_args, format_int, format_month, load_config
from src.common.spark import create_spark
from src.common.steps import StepError, require_step, reset_report, run_info, save_report, timed
from src.etl.ingest import check_months
from src.features.build_features import TARGET, month_number, period
from src.train.train import MODEL_NAMES, read_features

REPORT_NAME = "evaluate"
BASELINE = "route_mean"  # прогноз средней стоимостью маршрута, без модели
SAMPLE_ROWS = 20_000  # сколько тестовых строк берётся для графиков


def metrics_from_sums(rows: int, sum_y: float, sum_y2: float, sum_se: float, sum_ae: float) -> dict:
    """RMSE, MAE и R² из сумм, посчитанных одним проходом по данным."""
    if not rows:
        return {"rows": 0, "rmse": None, "mae": None, "r2": None}
    total_variance = sum_y2 - sum_y * sum_y / rows
    return {
        "rows": rows,
        "rmse": math.sqrt(sum_se / rows),
        "mae": sum_ae / rows,
        "r2": 1 - sum_se / total_variance if total_variance > 0 else None,
    }


def error_sums(predictions: DataFrame, prediction: str) -> list:
    """Суммы для метрик по каждому месяцу теста. Один проход по данным."""
    error = F.col(prediction) - F.col(TARGET)
    return (
        predictions.groupBy("year", "month")
        .agg(
            F.count(F.lit(1)).alias("rows"),
            F.sum(TARGET).alias("sum_y"),
            F.sum(F.col(TARGET) * F.col(TARGET)).alias("sum_y2"),
            F.sum(error * error).alias("sum_se"),
            F.sum(F.abs(error)).alias("sum_ae"),
        )
        .orderBy("year", "month")
        .collect()
    )


def summarize(rows: list) -> dict:
    """Метрики на всём тесте и по месяцам из сумм error_sums."""
    keys = ("rows", "sum_y", "sum_y2", "sum_se", "sum_ae")
    overall = metrics_from_sums(*[sum(row[key] for row in rows) for key in keys])
    overall["by_month"] = {
        format_month((row["year"], row["month"])): metrics_from_sums(*[row[key] for key in keys])
        for row in rows
    }
    return overall


def test_set(spark: SparkSession, cfg: Config, months: list[Month]) -> DataFrame:
    selected = [month_number(month) for month in months if month >= cfg.test_start]
    if not selected:
        raise StepError(
            f"среди месяцев нет ни одного тестового (тест — с {format_month(cfg.test_start)})"
        )
    return read_features(spark, cfg).filter(period().isin(*selected))


def draw_plots(sample: list, metrics: dict, importances: dict, directory: Path) -> list[str]:
    """Графики по выборке предсказаний и метрикам. Возвращает имена файлов."""
    import matplotlib

    matplotlib.use("Agg")  # рисуем в файл, без окна
    import matplotlib.pyplot as plt

    actual = [row[TARGET] for row in sample]
    files = []

    figure, axes = plt.subplots(1, 2, figsize=(11, 5), sharey=True)
    limit = max(actual) if actual else 1
    for axis, name in zip(axes, MODEL_NAMES):
        axis.scatter(actual, [row[name] for row in sample], s=2, alpha=0.3)
        axis.plot([0, limit], [0, limit], color="black", linewidth=1)
        axis.set_title(f"{name}: R² {metrics[name]['r2']:.3f}, MAE {metrics[name]['mae']:.2f} $")
        axis.set_xlabel("фактическая стоимость, $")
    axes[0].set_ylabel("прогноз, $")
    files.append(save_figure(figure, directory, "actual_vs_predicted.png"))

    figure, axis = plt.subplots(figsize=(8, 5))
    residuals = [row["gbt"] - row[TARGET] for row in sample]
    axis.hist(residuals, bins=100, range=(-40, 40))
    axis.set_title("Ошибка прогноза GBT на тесте")
    axis.set_xlabel("прогноз минус факт, $")
    axis.set_ylabel("поездок в выборке")
    files.append(save_figure(figure, directory, "residuals.png"))

    figure, axis = plt.subplots(figsize=(8, 6))
    names = list(importances)[::-1]
    axis.barh(names, [importances[name] for name in names])
    axis.set_title("Важность признаков GBT")
    files.append(save_figure(figure, directory, "feature_importance.png"))

    figure, axis = plt.subplots(figsize=(9, 5))
    for name in (*MODEL_NAMES, BASELINE):
        by_month = metrics[name]["by_month"]
        axis.plot(
            list(by_month), [value["mae"] for value in by_month.values()], marker="o", label=name
        )
    axis.set_title("MAE по месяцам теста")
    axis.set_ylabel("MAE, $")
    axis.legend()
    figure.autofmt_xdate()
    files.append(save_figure(figure, directory, "mae_by_month.png"))
    return files


def save_figure(figure, directory: Path, name: str) -> str:
    import matplotlib.pyplot as plt

    figure.tight_layout()
    figure.savefig(directory / name, dpi=120)
    plt.close(figure)
    return name


def run_evaluate(spark: SparkSession, cfg: Config, months: list[Month]) -> dict:
    """Оценивает сохранённые модели на тестовых месяцах и пишет метрики и графики."""
    started = time.time()
    reset_report(spark, cfg, REPORT_NAME)
    check_months(months)
    train_report = require_step(spark, cfg, "train", months)

    test = test_set(spark, cfg, months)
    models = {name: PipelineModel.load(cfg.model_path(name)) for name in MODEL_NAMES}
    metrics, seconds = {}, {}
    for name, model in models.items():
        scored = model.transform(test).select(TARGET, "year", "month", "prediction")
        rows, seconds[name] = timed(lambda: error_sums(scored, "prediction"))
        metrics[name] = summarize(rows)
    metrics[BASELINE] = summarize(error_sums(test, "route_mean_total"))
    if not metrics["gbt"]["rows"]:
        raise StepError("в тестовых месяцах нет строк")

    # Выборка для графиков: обе модели предсказывают на одних и тех же строках
    fraction = min(1.0, 2 * SAMPLE_ROWS / metrics["gbt"]["rows"])
    sample = test.sample(withReplacement=False, fraction=fraction, seed=cfg.seed).limit(SAMPLE_ROWS)
    for name, model in models.items():
        columns = sample.columns
        sample = model.transform(sample).select(*columns, F.col("prediction").alias(name))
    collected = [row.asDict() for row in sample.select(TARGET, *MODEL_NAMES).collect()]

    importances = train_report["models"]["gbt"]["feature_importances"]
    with tempfile.TemporaryDirectory() as directory:
        files = draw_plots(collected, metrics, importances, Path(directory))
        for name in files:
            storage.upload(spark, str(Path(directory) / name), cfg.model_path(f"plots/{name}"))

    result = {
        "test_months": sorted({month for name in metrics for month in metrics[name]["by_month"]}),
        "metrics": metrics,
        "predict_seconds": seconds,
        "train_seconds": {
            name: train_report["models"][name]["train_seconds"] for name in MODEL_NAMES
        },
        "train_rows": train_report["train_rows"],
        "plots": [cfg.model_path(f"plots/{name}") for name in files],
    }
    storage.write_text(
        spark, cfg.model_path("metrics.json"), json.dumps(result, ensure_ascii=False, indent=2)
    )
    report = {"run": run_info(spark, cfg, months, started), **result}
    return save_report(spark, cfg, REPORT_NAME, report)


def print_summary(cfg: Config, report: dict) -> None:
    print(f"Тест: {', '.join(report['test_months'])}")
    print(f"{'модель':<11}{'строк':>12}{'RMSE':>9}{'MAE':>9}{'R²':>8}{'обучение, с':>14}")
    for name in (*MODEL_NAMES, BASELINE):
        metrics = report["metrics"][name]
        train = report["train_seconds"].get(name, "—")
        print(
            f"{name:<11}{format_int(metrics['rows']):>12}{metrics['rmse']:>9.2f}"
            f"{metrics['mae']:>9.2f}{metrics['r2']:>8.3f}{train:>14}"
        )
    print(f"Метрики: {cfg.model_path('metrics.json')}")
    print(f"Графики: {cfg.model_path('plots')}")
    print(f"Отчёт: {cfg.report_path(REPORT_NAME)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Оценка моделей стоимости поездки")
    add_common_args(parser)
    args = parser.parse_args()

    cfg = load_config(args.config, args.env)
    months = cfg.months
    spark = create_spark(cfg, "farecast-evaluate")
    print(f"Профиль: {cfg.env}; месяцев: {len(months)}; Spark {spark.version}")
    try:
        report = run_evaluate(spark, cfg, months)
    except StepError as error:
        sys.exit(f"Ошибка: {error}")
    finally:
        spark.stop()

    print_summary(cfg, report)


if __name__ == "__main__":
    main()
