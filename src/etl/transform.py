"""Очистка поездок и запись слоя processed.

Используемые библиотеки: pyspark.

Сессия создаётся в src/common/spark.py (create_spark). Где лежат данные — в локальной папке или
в бакете Object Storage (s3a://, endpoint storage.yandexcloud.net), — определяет профиль
в конфиге; код шага от этого не зависит.

Что делает шаг:
  - берёт поездки в единой схеме вызовом read_trips из src/etl/ingest.py;
  - отбрасывает строки по правилам очистки и считает, сколько строк отброшено каждым правилом;
  - присоединяет к поездкам названия зон посадки и высадки (broadcast join со справочником);
  - пишет processed/trips: Parquet со сжатием zstd, партиции по году и месяцу файла;
  - замеряет, что даёт кеширование, и сравнивает zstd со snappy по размеру и времени записи;
  - записывает отчёт о запуске в reports/transform.json.

Шаг работает только с месяцами, которые проверил ingest: без его отчёта со статусом «ok»
очистка не запускается.

Запуск:

    python -m src.etl.transform                # месяцы из профиля
    python -m src.etl.transform --env cluster  # весь период, данные в бакете
"""

from __future__ import annotations

import argparse
import sys
import time
from functools import reduce

from pyspark import StorageLevel
from pyspark.sql import Column, DataFrame, SparkSession
from pyspark.sql import functions as F

from src.common import storage
from src.common.config import (
    Config,
    Month,
    add_common_args,
    format_int,
    format_month,
    load_config,
)
from src.common.spark import create_spark
from src.common.steps import (
    StepError,
    require_step,
    reset_report,
    run_info,
    save_report,
    timed,
)
from src.etl.ingest import check_months, read_trips, require_utc
from src.etl.schemas import PROCESSED_TRIPS_SCHEMA, ZONE_NAME_COLUMNS

REPORT_NAME = "transform"

# Коды payment_type из словаря данных TLC: 3 — No charge, 4 — Dispute, 6 — Voided trip.
# Сумма у таких поездок не является ценой поездки: её не взяли, оспорили или отменили.
UNPAID_PAYMENT_TYPES = (3, 4, 6)

# Составляющие стоимости и итог. Ни одна из них не может быть отрицательной.
AMOUNT_COLUMNS = (
    "fare_amount",
    "extra",
    "mta_tax",
    "tip_amount",
    "tolls_amount",
    "improvement_surcharge",
    "congestion_surcharge",
    "airport_fee",
    "total_amount",
)

# Колонки, у которых верхняя граница выбросов считается по квантилю
OUTLIER_COLUMNS = ("trip_distance", "duration_minutes", "total_amount")

# Точность приближённого квантиля: ошибка ранга не больше этой доли числа строк. Для квантиля
# 0.999 это диапазон 0.9989–0.9991. При 0.00001 промежуточные сводки на всём периоде
# не помещались в 4 ГБ памяти.
QUANTILE_ERROR = 0.0001

OUTPUT_COLUMNS = [field.name for field in PROCESSED_TRIPS_SCHEMA.fields]


# --- Месяцы обучения ---


def train_months(cfg: Config, months: list[Month]) -> list[Month]:
    """Месяцы обучения среди обрабатываемых. По ним считаются пороги выбросов."""
    selected = [month for month in months if month <= cfg.train_end]
    if not selected:
        raise StepError(
            f"среди месяцев нет ни одного месяца обучения (обучение — по "
            f"{format_month(cfg.train_end)} включительно), порог выбросов считать не по чему"
        )
    return selected


# --- Правила очистки ---


def add_duration(trips: DataFrame) -> DataFrame:
    """Длительность поездки в минутах. Нужна для правил очистки и для анализа."""
    seconds = F.col("dropoff_datetime").cast("double") - F.col("pickup_datetime").cast("double")
    return trips.withColumn("duration_minutes", seconds / 60)


def any_of(conditions: list[Column]) -> Column:
    return reduce(lambda left, right: left | right, conditions)


def fixed_rules(cfg: Config, zone_ids: list[int]) -> list[tuple[str, Column, str]]:
    """Правила с постоянными порогами: (имя, условие отбрасывания, описание).

    Строка отбрасывается первым правилом, условие которого выполнено, и считается только
    в нём. Пустое значение в обязательной колонке — тоже причина отбросить строку.
    """
    min_seconds = cfg.cleaning["min_duration_seconds"]
    max_speed = cfg.cleaning["max_speed_mph"]
    pickup = F.col("pickup_datetime")
    distance = F.col("trip_distance")
    duration = F.col("duration_minutes")
    total = F.col("total_amount")
    file_period = F.col("year") * 100 + F.col("month")
    speed = distance / (duration / 60)
    zones = [F.col(f"{side}_location_id") for side in ("pickup", "dropoff")]
    return [
        (
            "outside_month",
            pickup.isNull() | (F.year(pickup) * 100 + F.month(pickup) != file_period),
            "время посадки вне месяца файла",
        ),
        (
            "unpaid",
            F.col("payment_type").isin(*UNPAID_PAYMENT_TYPES),
            "поездка без оплаты: No charge, Dispute или Voided trip",
        ),
        (
            "bad_amount",
            total.isNull() | (total <= 0) | any_of([F.col(name) < 0 for name in AMOUNT_COLUMNS]),
            "отрицательная составляющая стоимости или итог не больше нуля",
        ),
        (
            "bad_distance",
            distance.isNull() | (distance <= 0),
            "расстояние не больше нуля",
        ),
        (
            "bad_duration",
            duration.isNull() | (duration < min_seconds / 60),
            f"поездка короче {min_seconds} с или высадка раньше посадки",
        ),
        (
            "bad_speed",
            speed > max_speed,
            f"средняя скорость выше {max_speed} миль в час",
        ),
        (
            "unknown_zone",
            any_of([zone.isNull() | ~zone.isin(*zone_ids) for zone in zones]),
            "зоны посадки или высадки нет в справочнике",
        ),
    ]


def outlier_rule(thresholds: dict[str, float]) -> tuple[str, Column, str]:
    limits = ", ".join(f"{name} > {value:g}" for name, value in thresholds.items())
    return (
        "outlier",
        any_of([F.col(name) > value for name, value in thresholds.items()]),
        f"выброс по квантилю месяцев обучения: {limits}",
    )


def drop_reason(rules: list[tuple[str, Column, str]]) -> Column:
    """Имя первого правила, по которому строку нужно отбросить; null, если строка остаётся."""
    reason = None
    for name, condition, _ in rules:
        reason = F.when(condition, name) if reason is None else reason.when(condition, name)
    return reason


def outlier_thresholds(
    trips: DataFrame, cfg: Config, rules: list[tuple[str, Column, str]], months: list[Month]
) -> dict[str, float]:
    """Верхние границы выбросов: квантиль по строкам месяцев обучения, прошедшим остальные правила.

    Пороги считаются только по месяцам обучения, чтобы тестовые данные не влияли на то, как
    очищаются данные для обучения. К тестовым месяцам применяются те же пороги.
    """
    periods = [year * 100 + month for year, month in months]
    candidates = trips.filter(
        drop_reason(rules).isNull() & (F.col("year") * 100 + F.col("month")).isin(*periods)
    )
    quantile = cfg.cleaning["upper_quantile"]
    values = candidates.approxQuantile(list(OUTLIER_COLUMNS), [quantile], QUANTILE_ERROR)
    if not all(values):
        raise StepError("в месяцах обучения после очистки не осталось строк")
    return {name: value[0] for name, value in zip(OUTLIER_COLUMNS, values)}


# --- Зоны ---


def read_zones(spark: SparkSession, cfg: Config) -> DataFrame:
    if not storage.exists(spark, cfg.zones_path):
        raise StepError(
            f"нет справочника зон {cfg.zones_path}; сначала запустите python -m src.etl.ingest"
        )
    return spark.read.parquet(cfg.zones_path)


def add_zone_names(trips: DataFrame, zones: DataFrame) -> DataFrame:
    """Названия зон посадки и высадки.

    Справочник на 265 строк рассылается всем исполнителям целиком (broadcast), поэтому
    миллионы поездок не перемешиваются по сети ради соединения.
    """
    for side in ("pickup", "dropoff"):
        names = zones.select(
            F.col("location_id").alias(f"{side}_location_id"),
            *[F.col(name).alias(f"{side}_{name}") for name in ZONE_NAME_COLUMNS],
        )
        trips = trips.join(F.broadcast(names), f"{side}_location_id", "left")
    return trips.select(*OUTPUT_COLUMNS)


# --- Подсчёт отброшенного ---


def count_by_month(rows: list[dict], months: list[Month], rule_names: list[str]) -> list[dict]:
    """Сколько строк было, осталось и отброшено каждым правилом, по месяцам.

    rows — результат группировки по year, month и drop_reason.
    """
    entries = {
        format_month(month): {
            "month": format_month(month),
            "rows_in": 0,
            "rows_out": 0,
            "dropped": {name: 0 for name in rule_names},
        }
        for month in months
    }
    for row in rows:
        entry = entries[format_month((row["year"], row["month"]))]
        entry["rows_in"] += row["count"]
        if row["drop_reason"] is None:
            entry["rows_out"] += row["count"]
        else:
            entry["dropped"][row["drop_reason"]] += row["count"]
    return [entries[format_month(month)] for month in sorted(months)]


def share(part: int, whole: int) -> float:
    return round(100 * part / whole, 2) if whole else 0.0


# --- Кеширование и запись ---


def cached_bytes(spark: SparkSession) -> tuple[int, int]:
    """Сколько занимают закешированные данные: в памяти и на диске исполнителей."""
    infos = spark.sparkContext._jsc.sc().getRDDStorageInfo()
    return sum(info.memSize() for info in infos), sum(info.diskSize() for info in infos)


def measure_cache(spark: SparkSession, frame: DataFrame) -> dict:
    """Время одного и того же действия без кеша, с заполнением кеша и из кеша.

    После замера данные остаются в кеше: из него пишутся оба варианта Parquet.
    """
    rows, plain = timed(frame.count)
    frame.persist(StorageLevel.MEMORY_AND_DISK)
    _, fill = timed(frame.count)
    _, cached = timed(frame.count)
    memory, disk = cached_bytes(spark)
    return {
        "storage_level": "MEMORY_AND_DISK",
        "rows": rows,
        "count_without_cache_s": plain,
        "count_filling_cache_s": fill,
        "count_from_cache_s": cached,
        "memory_bytes": memory,
        "disk_bytes": disk,
    }


def write_parquet(frame: DataFrame, path: str, codec: str) -> float:
    """Пишет поездки с партициями по году и месяцу файла. Возвращает время записи."""
    writer = frame.write.mode("overwrite").option("compression", codec)
    _, seconds = timed(lambda: writer.partitionBy("year", "month").parquet(path))
    return seconds


def compare_codecs(spark: SparkSession, cfg: Config, frame: DataFrame) -> list[dict]:
    """Пишет результат в zstd (рабочая копия) и snappy (для сравнения, потом удаляется).

    Обе записи читают одни и те же данные из кеша, поэтому разница во времени — это разница
    в сжатии и объёме записи.
    """
    results = []
    check_path = cfg.path("processed", "_codec_check")
    for codec, path in ((cfg.compression, cfg.trips_path), ("snappy", check_path)):
        seconds = write_parquet(frame, path, codec)
        results.append({"codec": codec, "seconds": seconds, "bytes": storage.size(spark, path)})
    storage.delete(spark, check_path, recursive=True)
    return results


# --- Запуск шага ---


def run_transform(spark: SparkSession, cfg: Config, months: list[Month]) -> dict:
    """Очищает поездки указанных месяцев, пишет processed/trips и отчёт шага."""
    started = time.time()
    reset_report(spark, cfg, REPORT_NAME)
    check_months(months)
    require_utc(spark)
    # Очищать можно только месяцы, которые ingest прочитал без расхождений.
    require_step(spark, cfg, "ingest", months)
    learning = train_months(cfg, months)

    zones = read_zones(spark, cfg)
    zone_ids = [row["location_id"] for row in zones.select("location_id").collect()]
    trips = add_duration(read_trips(spark, cfg, months))

    rules = fixed_rules(cfg, zone_ids)
    thresholds = outlier_thresholds(trips, cfg, rules, learning)
    rules.append(outlier_rule(thresholds))
    flagged = trips.withColumn("drop_reason", drop_reason(rules))

    grouped = flagged.groupBy("year", "month", "drop_reason").count().collect()
    rule_names = [name for name, _, _ in rules]
    by_month = count_by_month([row.asDict() for row in grouped], months, rule_names)

    clean = add_zone_names(flagged.filter(F.col("drop_reason").isNull()), zones)
    try:
        cache = measure_cache(spark, clean)
        codecs = compare_codecs(spark, cfg, clean)
    finally:
        clean.unpersist()

    rows_in = sum(entry["rows_in"] for entry in by_month)
    rows_out = sum(entry["rows_out"] for entry in by_month)
    dropped = {name: sum(entry["dropped"][name] for entry in by_month) for name in rule_names}
    report = {
        "run": run_info(spark, cfg, months, started),
        "output": {"path": cfg.trips_path, "partitions": sum(1 for e in by_month if e["rows_out"])},
        "rules": [{"name": name, "description": text} for name, _, text in rules],
        "thresholds": {
            "quantile": cfg.cleaning["upper_quantile"],
            "computed_on": [format_month(month) for month in learning],
            "values": thresholds,
        },
        "totals": {
            "rows_in": rows_in,
            "rows_out": rows_out,
            "dropped": rows_in - rows_out,
            "dropped_percent": share(rows_in - rows_out, rows_in),
        },
        "dropped": dropped,
        "months": by_month,
        "cache": cache,
        "codecs": codecs,
    }
    return save_report(spark, cfg, REPORT_NAME, report)


def print_summary(cfg: Config, report: dict) -> None:
    thresholds = report["thresholds"]
    values = thresholds["values"]
    print(
        f"Пороги выбросов (квантиль {thresholds['quantile']} по месяцам обучения, "
        f"{len(thresholds['computed_on'])}): расстояние {values['trip_distance']:.2f} мили, "
        f"длительность {values['duration_minutes']:.1f} мин, "
        f"стоимость {values['total_amount']:.2f} $"
    )
    totals = report["totals"]
    print("Отброшено:")
    for rule in report["rules"]:
        count = report["dropped"][rule["name"]]
        percent = share(count, totals["rows_in"])
        print(
            f"  {rule['name']:<14}{format_int(count):>12}  {percent:>5.2f} %  {rule['description']}"
        )
    for entry in report["months"]:
        print(
            f"{entry['month']}  было {format_int(entry['rows_in']):>11}  "
            f"осталось {format_int(entry['rows_out']):>11}  "
            f"отброшено {share(entry['rows_in'] - entry['rows_out'], entry['rows_in']):.2f} %"
        )
    cache = report["cache"]
    print(
        f"Кеш ({cache['storage_level']}): count без кеша {cache['count_without_cache_s']} с, "
        f"с заполнением кеша {cache['count_filling_cache_s']} с, "
        f"из кеша {cache['count_from_cache_s']} с; "
        f"в памяти {cache['memory_bytes'] / 1e6:.1f} МБ, "
        f"на диске {cache['disk_bytes'] / 1e6:.1f} МБ"
    )
    print(
        "Запись: "
        + "; ".join(
            f"{item['codec']} {item['seconds']} с, {item['bytes'] / 1e6:.1f} МБ"
            for item in report["codecs"]
        )
    )
    print(
        f"Всего: было {format_int(totals['rows_in'])}, осталось {format_int(totals['rows_out'])}, "
        f"отброшено {totals['dropped_percent']:.2f} %; время шага {report['run']['seconds']} с"
    )
    print(f"Результат: {report['output']['path']}")
    print(f"Отчёт: {cfg.report_path(REPORT_NAME)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Очистка поездок и запись слоя processed")
    add_common_args(parser)
    args = parser.parse_args()

    cfg = load_config(args.config, args.env)
    months = cfg.months
    spark = create_spark(cfg, "farecast-transform")
    print(
        f"Профиль: {cfg.env}; месяцев: {len(months)}; Spark {spark.version}; "
        f"откуда: {cfg.path('raw')}"
    )
    try:
        report = run_transform(spark, cfg, months)
    except StepError as error:
        sys.exit(f"Ошибка: {error}")
    finally:
        spark.stop()

    print_summary(cfg, report)


if __name__ == "__main__":
    main()
