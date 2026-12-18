"""Обучение моделей стоимости поездки: GBTRegressor и линейная регрессия для сравнения.

Используемые библиотеки: pyspark (Spark MLlib).

Сессия создаётся в src/common/spark.py (create_spark). Где лежат данные — в локальной папке или
в бакете Object Storage (s3a://, endpoint storage.yandexcloud.net), — определяет профиль
в конфиге; код шага от этого не зависит.

Модели учатся только на месяцах обучения (по split.train_end включительно), тестовые месяцы
здесь не читаются: их оценивает src/train/evaluate.py. Если в профиле задана доля
sample_fraction, обе модели учатся на одной и той же случайной выборке.

Каждая модель сохраняется в models/ как PipelineModel: вместе с ней сохраняется сборка вектора
признаков, поэтому модель применяется прямо к таблице features.

Запуск:

    python -m src.train.train                # месяцы из профиля
    python -m src.train.train --env cluster  # весь период, данные в бакете
"""

from __future__ import annotations

import argparse
import sys
import time

from pyspark import StorageLevel
from pyspark.ml import Pipeline
from pyspark.ml.feature import OneHotEncoder, VectorAssembler
from pyspark.ml.regression import GBTRegressor, LinearRegression
from pyspark.sql import DataFrame, SparkSession

from src.common.config import Config, Month, add_common_args, format_int, load_config
from src.common.spark import create_spark
from src.common.steps import StepError, require_step, reset_report, run_info, save_report, timed
from src.etl.ingest import check_months
from src.features.build_features import (
    FEATURE_COLUMNS,
    TABLE_SCHEMA,
    TARGET,
    month_number,
    period,
)

REPORT_NAME = "train"
MODEL_NAMES = ("gbt", "linear")

# Для линейной регрессии часы, дни недели, месяцы и способ оплаты — категории, а не числа:
# стоимость не растёт равномерно от 0 до 23 часов.
LINEAR_CATEGORIES = ["pickup_hour", "pickup_weekday", "pickup_month", "payment_type"]
# Номер зоны для линейной модели бессмыслен, зоны она видит через средние стоимости.
LINEAR_SKIPPED = ["pickup_location_id", "dropoff_location_id"]


def gbt_pipeline(cfg: Config) -> Pipeline:
    params = cfg.train["gbt"]
    assembler = VectorAssembler(inputCols=FEATURE_COLUMNS, outputCol="features")
    model = GBTRegressor(
        featuresCol="features",
        labelCol=TARGET,
        maxIter=int(params["max_iter"]),
        maxDepth=int(params["max_depth"]),
        maxBins=int(params["max_bins"]),
        stepSize=float(params["step_size"]),
        seed=cfg.seed,
    )
    return Pipeline(stages=[assembler, model])


def linear_pipeline(cfg: Config) -> Pipeline:
    encoded = [f"{name}_onehot" for name in LINEAR_CATEGORIES]
    numeric = [
        name
        for name in FEATURE_COLUMNS
        if name not in LINEAR_CATEGORIES and name not in LINEAR_SKIPPED
    ]
    # handleInvalid="keep": значение, которого не было в обучении, не ломает предсказание.
    encoder = OneHotEncoder(inputCols=LINEAR_CATEGORIES, outputCols=encoded, handleInvalid="keep")
    assembler = VectorAssembler(inputCols=numeric + encoded, outputCol="features")
    model = LinearRegression(
        featuresCol="features",
        labelCol=TARGET,
        regParam=float(cfg.train["linear"]["reg_param"]),
        elasticNetParam=0.0,
    )
    return Pipeline(stages=[encoder, assembler, model])


def read_features(spark: SparkSession, cfg: Config) -> DataFrame:
    return spark.read.schema(TABLE_SCHEMA).parquet(cfg.features_path)


def training_set(spark: SparkSession, cfg: Config, months: list[Month]) -> DataFrame:
    """Строки месяцев обучения; при sample_fraction < 1 — случайная выборка из них."""
    learning = [month_number(month) for month in months if month <= cfg.train_end]
    if not learning:
        raise StepError("среди месяцев нет ни одного месяца обучения")
    frame = read_features(spark, cfg).filter(period().isin(*learning))
    fraction = cfg.train_sample_fraction
    if fraction < 1:
        frame = frame.sample(withReplacement=False, fraction=fraction, seed=cfg.seed)
    return frame


def run_train(spark: SparkSession, cfg: Config, months: list[Month]) -> dict:
    """Учит обе модели на одной выборке и сохраняет их в models/."""
    started = time.time()
    reset_report(spark, cfg, REPORT_NAME)
    check_months(months)
    require_step(spark, cfg, "features", months)

    # Обе модели учатся на одних и тех же строках, а градиентный бустинг проходит по данным
    # десятки раз: выборка держится в памяти, а что не поместилось, Spark кладёт на диск.
    train = training_set(spark, cfg, months).persist(StorageLevel.MEMORY_AND_DISK)
    try:
        rows = train.count()
        if not rows:
            raise StepError("в выборке для обучения нет строк")
        models = {}
        for name, pipeline in (("linear", linear_pipeline(cfg)), ("gbt", gbt_pipeline(cfg))):
            fitted, seconds = timed(lambda: pipeline.fit(train))
            fitted.write().overwrite().save(cfg.model_path(name))
            models[name] = {"path": cfg.model_path(name), "train_seconds": seconds}
            if name == "gbt":
                importances = fitted.stages[-1].featureImportances.toArray()
                models[name]["feature_importances"] = dict(
                    sorted(
                        zip(FEATURE_COLUMNS, map(float, importances)),
                        key=lambda item: -item[1],
                    )
                )
    finally:
        train.unpersist()

    report = {
        "run": run_info(spark, cfg, months, started),
        "train_rows": rows,
        "sample_fraction": cfg.train_sample_fraction,
        "seed": cfg.seed,
        "params": {"gbt": cfg.train["gbt"], "linear": cfg.train["linear"]},
        "features": FEATURE_COLUMNS,
        "models": models,
    }
    return save_report(spark, cfg, REPORT_NAME, report)


def print_summary(cfg: Config, report: dict) -> None:
    print(
        f"Выборка для обучения: {format_int(report['train_rows'])} строк "
        f"(доля {report['sample_fraction']})"
    )
    for name in MODEL_NAMES:
        model = report["models"][name]
        print(f"{name:<7} обучение {model['train_seconds']} с, сохранена в {model['path']}")
    top = list(report["models"]["gbt"]["feature_importances"].items())[:5]
    print("Важность признаков (GBT): " + ", ".join(f"{name} {value:.2f}" for name, value in top))
    print(f"Время шага {report['run']['seconds']} с")
    print(f"Отчёт: {cfg.report_path(REPORT_NAME)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Обучение моделей стоимости поездки")
    add_common_args(parser)
    args = parser.parse_args()

    cfg = load_config(args.config, args.env)
    months = cfg.months
    spark = create_spark(cfg, "farecast-train")
    print(f"Профиль: {cfg.env}; месяцев: {len(months)}; Spark {spark.version}")
    try:
        report = run_train(spark, cfg, months)
    except StepError as error:
        sys.exit(f"Ошибка: {error}")
    finally:
        spark.stop()

    print_summary(cfg, report)


if __name__ == "__main__":
    main()
