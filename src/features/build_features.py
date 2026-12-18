"""Признаки для модели стоимости поездки: слой features.

Используемые библиотеки: pyspark.

Сессия создаётся в src/common/spark.py (create_spark). Где лежат данные — в локальной папке или
в бакете Object Storage (s3a://, endpoint storage.yandexcloud.net), — определяет профиль
в конфиге; код шага от этого не зависит.

Признаки — только то, что известно в момент заказа: время и день недели, зоны посадки
и высадки, расстояние, число пассажиров и способ оплаты. Суммы поездки, длительность и код
тарифа (он фиксируется в конце поездки) в признаки не входят.

Зон 265, и номер зоны сам по себе почти ничего не говорит о цене. Поэтому для маршрута
(пара зон) и для каждой зоны считается средняя стоимость поездки — только по месяцам обучения,
чтобы тестовые месяцы не подсказывали модели ответ. Редкие маршруты сглаживаются к общей
средней. Эти таблицы сохраняются в features/encodings: они понадобятся, чтобы считать признаки
для новых поездок.

Запуск:

    python -m src.features.build_features                # месяцы из профиля
    python -m src.features.build_features --env cluster  # весь период, данные в бакете
"""

from __future__ import annotations

import argparse
import sys
import time

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import DoubleType, IntegerType, StructField, StructType

from src.common.config import (
    Config,
    Month,
    add_common_args,
    format_int,
    format_month,
    load_config,
    parse_month,
)
from src.common.spark import create_spark
from src.common.steps import StepError, require_step, reset_report, run_info, save_report
from src.etl.ingest import check_months, require_utc
from src.etl.schemas import PROCESSED_TRIPS_SCHEMA

REPORT_NAME = "features"
TARGET = "total_amount"

# Значение service_zone у аэропортов в справочнике зон: JFK и LaGuardia — Airports,
# Ньюарк — EWR.
AIRPORT_SERVICE_ZONES = ("Airports", "EWR")

# Средняя стоимость: по маршруту и по каждой из зон
ENCODINGS = {
    "route_mean_total": ("pickup_location_id", "dropoff_location_id"),
    "pickup_mean_total": ("pickup_location_id",),
    "dropoff_mean_total": ("dropoff_location_id",),
}

# Признаки модели. Номера зон остаются числами: деревья делят их на диапазоны, а основное
# про зоны модель получает из средних стоимостей.
FEATURES_SCHEMA = StructType(
    [
        StructField("trip_distance", DoubleType()),
        StructField("pickup_hour", IntegerType()),
        StructField("pickup_weekday", IntegerType()),
        StructField("is_weekend", IntegerType()),
        StructField("pickup_month", IntegerType()),
        StructField("period_index", IntegerType()),
        StructField("passenger_count", IntegerType()),
        StructField("payment_type", IntegerType()),
        StructField("pickup_location_id", IntegerType()),
        StructField("dropoff_location_id", IntegerType()),
        StructField("pickup_airport", IntegerType()),
        StructField("dropoff_airport", IntegerType()),
        StructField("same_zone", IntegerType()),
        StructField("route_mean_total", DoubleType()),
        StructField("pickup_mean_total", DoubleType()),
        StructField("dropoff_mean_total", DoubleType()),
    ]
)
FEATURE_COLUMNS = [field.name for field in FEATURES_SCHEMA.fields]

# Признаки в таблице слоя features: сами признаки, целевая переменная и период файла
TABLE_SCHEMA = StructType(
    FEATURES_SCHEMA.fields
    + [
        StructField(TARGET, DoubleType()),
        StructField("year", IntegerType()),
        StructField("month", IntegerType()),
    ]
)


def period(year_column: str = "year", month_column: str = "month"):
    """Номер месяца для сравнения с границами: 2023-01 -> 202301."""
    return F.col(year_column) * 100 + F.col(month_column)


def month_number(month: Month) -> int:
    return month[0] * 100 + month[1]


def read_processed(spark: SparkSession, cfg: Config, months: list[Month]) -> DataFrame:
    """Очищенные поездки указанных месяцев. Схема задана явно, лишние партиции не читаются."""
    trips = spark.read.schema(PROCESSED_TRIPS_SCHEMA).parquet(cfg.trips_path)
    return trips.filter(period().isin(*[month_number(month) for month in months]))


def order_time_features(trips: DataFrame, cfg: Config) -> DataFrame:
    """Признаки, которые не зависят от других поездок."""
    start_year, start_month = parse_month(cfg.data["period"]["start"])
    pickup = F.col("pickup_datetime")
    weekday = F.dayofweek(pickup)  # 1 — воскресенье, 7 — суббота
    return trips.select(
        F.col("trip_distance"),
        F.hour(pickup).alias("pickup_hour"),
        weekday.alias("pickup_weekday"),
        weekday.isin(1, 7).cast("int").alias("is_weekend"),
        F.month(pickup).alias("pickup_month"),
        # Месяцев от начала периода: так модель видит, что цены со временем меняются.
        ((F.col("year") - start_year) * 12 + F.col("month") - start_month)
        .cast("int")
        .alias("period_index"),
        # Число пассажиров не заполнено у части поездок с payment_type = 0: -1 значит «неизвестно».
        F.coalesce(F.col("passenger_count"), F.lit(-1)).alias("passenger_count"),
        F.col("payment_type"),
        F.col("pickup_location_id"),
        F.col("dropoff_location_id"),
        F.col("pickup_service_zone")
        .isin(*AIRPORT_SERVICE_ZONES)
        .cast("int")
        .alias("pickup_airport"),
        F.col("dropoff_service_zone")
        .isin(*AIRPORT_SERVICE_ZONES)
        .cast("int")
        .alias("dropoff_airport"),
        (F.col("pickup_location_id") == F.col("dropoff_location_id"))
        .cast("int")
        .alias("same_zone"),
        F.col(TARGET),
        F.col("year"),
        F.col("month"),
    )


def mean_encodings(train: DataFrame, smoothing: float) -> tuple[float, dict[str, DataFrame]]:
    """Средняя стоимость по маршрутам и зонам на месяцах обучения.

    Сглаживание: (сумма + k * общая средняя) / (число поездок + k). У маршрута с парой поездок
    значение почти равно общей средней, у частого маршрута — его собственной средней.
    """
    overall = train.agg(F.avg(TARGET)).first()[0]
    if overall is None:
        raise StepError("в месяцах обучения нет поездок, средние стоимости считать не по чему")
    tables = {}
    for name, keys in ENCODINGS.items():
        tables[name] = train.groupBy(*keys).agg(
            ((F.sum(TARGET) + smoothing * overall) / (F.count(F.lit(1)) + smoothing)).alias(name),
            F.count(F.lit(1)).alias("trips"),
        )
    return overall, tables


def add_encodings(trips: DataFrame, overall: float, tables: dict[str, DataFrame]) -> DataFrame:
    """Присоединяет средние стоимости. Маршрут, которого не было в обучении, получает общую
    среднюю. Таблицы небольшие (маршрутов — десятки тысяч), их рассылают всем исполнителям."""
    for name, keys in ENCODINGS.items():
        table = tables[name].select(*keys, name)
        trips = trips.join(F.broadcast(table), list(keys), "left").withColumn(
            name, F.coalesce(F.col(name), F.lit(overall))
        )
    return trips.select(*[field.name for field in TABLE_SCHEMA.fields])


def run_features(spark: SparkSession, cfg: Config, months: list[Month]) -> dict:
    """Считает признаки для указанных месяцев и пишет их в features/trips."""
    started = time.time()
    reset_report(spark, cfg, REPORT_NAME)
    check_months(months)
    require_utc(spark)
    require_step(spark, cfg, "transform", months)
    train_months = [month for month in months if month <= cfg.train_end]
    if not train_months:
        raise StepError(
            f"среди месяцев нет ни одного месяца обучения (по {format_month(cfg.train_end)}), "
            "средние стоимости считать не по чему"
        )

    trips = order_time_features(read_processed(spark, cfg, months), cfg)
    train = trips.filter(period() <= month_number(cfg.train_end))
    overall, tables = mean_encodings(train, float(cfg.data["features"]["smoothing"]))
    encoding_sizes = {}
    for name, table in tables.items():
        table.write.mode("overwrite").parquet(cfg.encoding_path(name))
        # Дальше таблица читается из записанного файла: так она не считается заново.
        tables[name] = spark.read.parquet(cfg.encoding_path(name))
        encoding_sizes[name] = tables[name].count()

    features = add_encodings(trips, overall, tables)
    features.write.mode("overwrite").partitionBy("year", "month").parquet(cfg.features_path)

    written = spark.read.schema(TABLE_SCHEMA).parquet(cfg.features_path)
    counts = written.groupBy("year", "month").count().collect()
    rows = {format_month((row["year"], row["month"])): row["count"] for row in counts}
    test_rows = sum(count for label, count in rows.items() if parse_month(label) >= cfg.test_start)
    train_rows = sum(count for label, count in rows.items() if parse_month(label) <= cfg.train_end)
    report = {
        "run": run_info(spark, cfg, months, started),
        "output": {"path": cfg.features_path},
        "features": FEATURE_COLUMNS,
        "target": TARGET,
        "split": {
            "train_end": format_month(cfg.train_end),
            "test_start": format_month(cfg.test_start),
            "train_rows": train_rows,
            "test_rows": test_rows,
        },
        "encodings": {
            "computed_on": [format_month(month) for month in train_months],
            "smoothing": cfg.data["features"]["smoothing"],
            "overall_mean": overall,
            "rows": encoding_sizes,
        },
        "months": [
            {"month": label, "rows": rows.get(label, 0)} for label in map(format_month, months)
        ],
    }
    return save_report(spark, cfg, REPORT_NAME, report)


def print_summary(cfg: Config, report: dict) -> None:
    split = report["split"]
    encodings = report["encodings"]
    print(f"Признаков: {len(report['features'])}: {', '.join(report['features'])}")
    routes = format_int(encodings["rows"]["route_mean_total"])
    print(
        f"Средние стоимости по месяцам обучения ({len(encodings['computed_on'])}): "
        f"общая {encodings['overall_mean']:.2f} $, маршрутов {routes}"
    )
    for entry in report["months"]:
        print(f"{entry['month']}  строк {format_int(entry['rows']):>11}")
    print(
        f"Обучение по {split['train_end']}: {format_int(split['train_rows'])} строк; "
        f"тест с {split['test_start']}: {format_int(split['test_rows'])} строк; "
        f"время шага {report['run']['seconds']} с"
    )
    print(f"Результат: {report['output']['path']}")
    print(f"Отчёт: {cfg.report_path(REPORT_NAME)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Признаки для модели стоимости поездки")
    add_common_args(parser)
    args = parser.parse_args()

    cfg = load_config(args.config, args.env)
    months = cfg.months
    spark = create_spark(cfg, "farecast-features")
    print(f"Профиль: {cfg.env}; месяцев: {len(months)}; Spark {spark.version}")
    try:
        report = run_features(spark, cfg, months)
    except StepError as error:
        sys.exit(f"Ошибка: {error}")
    finally:
        spark.stop()

    print_summary(cfg, report)


if __name__ == "__main__":
    main()
