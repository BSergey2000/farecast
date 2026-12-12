"""Чтение слоя raw: явные схемы, приведение к единой схеме, проверка прочитанного.

Используемые библиотеки: pyspark.

Сессия создаётся в src/common/spark.py (create_spark). Где лежат данные — в локальной папке или
в бакете Object Storage (s3a://, endpoint storage.yandexcloud.net), — определяет профиль
в конфиге; код шага от этого не зависит.

Модуль используется двумя способами.

1. Как библиотека. read_trips(spark, cfg) возвращает поездки в единой схеме, её вызывает шаг
   очистки. Отдельная копия поездок здесь не сохраняется: исходные файлы уже лежат в Parquet,
   а единая схема получается при чтении.

2. Как скрипт:
     - читает каждый месячный файл и сверяет прочитанное с raw/manifest.json;
     - переводит справочник зон из CSV в Parquet (processed/zones);
     - записывает отчёт о запуске в reports/ingest.json.
   Если файл не удаётся прочитать без потерь, шаг завершается с ошибкой и сам ничего
   не исправляет.

Запуск:

    python -m src.etl.ingest                           # месяцы из профиля
    python -m src.etl.ingest --months 2023-01 2023-02  # только указанные месяцы
    python -m src.etl.ingest --env cluster             # весь период, данные в бакете
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from datetime import datetime, timezone
from functools import reduce

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import IntegerType, StructType

from src.common import storage
from src.common.config import (
    Config,
    Month,
    add_common_args,
    add_months_arg,
    format_int,
    format_month,
    load_config,
    selected_months,
)
from src.common.spark import create_spark, error_summary
from src.etl.schemas import (
    PERIOD_COLUMNS,
    SOURCE_SCHEMAS,
    TRIPS_SCHEMA,
    ZONES_RENAMES,
    ZONES_SOURCE_SCHEMA,
    schema_mapping,
    unified_name,
)

REPORT_NAME = "ingest"
TIME_FORMAT = "yyyy-MM-dd HH:mm:ss"

# Колонки единой схемы без периода файла
TRIP_FIELDS = [field for field in TRIPS_SCHEMA.fields if field.name not in PERIOD_COLUMNS]
INT_COLUMNS = [field.name for field in TRIP_FIELDS if isinstance(field.dataType, IntegerType)]


class IngestError(ValueError):
    """Шаг не может прочитать данные: нет файла, файл повреждён, незнакомая схема и т. п."""


# --- Определение варианта файла ---


def schema_signature(schema: StructType) -> dict[str, str]:
    """Имена и типы колонок без учёта порядка и признака nullable."""
    # Spark 3.4 и новее показывает время без часового пояса как timestamp_ntz.
    # Для сверки это тот же тип: читаем мы его всегда как timestamp.
    return {
        field.name: field.dataType.simpleString().replace("timestamp_ntz", "timestamp")
        for field in schema.fields
    }


def signature_difference(actual: dict[str, str], expected: dict[str, str]) -> list[str]:
    """Чем схема файла отличается от ожидаемой."""
    lines = [f"нет колонки {name}" for name in expected if name not in actual]
    lines += [f"лишняя колонка {name} ({actual[name]})" for name in actual if name not in expected]
    lines += [
        f"колонка {name} имеет тип {actual[name]} вместо {expected[name]}"
        for name in expected
        if name in actual and actual[name] != expected[name]
    ]
    return lines


def detect_variant(file_schema: StructType) -> str:
    """Определяет вариант исходного файла по его собственной схеме.

    Вариант выбирается по содержимому файла, а не по дате в имени: TLC может перевыпустить
    любой месяц в другой схеме. Файл с незнакомой схемой не читается вообще, потому что
    при чтении с явной схемой Spark не сообщает о лишних колонках, а вместо недостающих
    молча подставляет null.
    """
    actual = schema_signature(file_schema)
    differences = {}
    for variant, schema in SOURCE_SCHEMAS.items():
        difference = signature_difference(actual, schema_signature(schema))
        if not difference:
            return variant
        differences[variant] = difference
    closest = min(differences, key=lambda variant: len(differences[variant]))
    raise IngestError(
        f"неизвестная схема файла; отличия от варианта {closest}: "
        + "; ".join(differences[closest])
    )


# --- Чтение поездок ---


def require_utc(spark: SparkSession) -> None:
    """Проверяет часовой пояс сессии.

    Время в файлах TLC — местное время Нью-Йорка без часового пояса. Spark читает его
    как моменты в UTC, поэтому час и день недели совпадают с исходными только при поясе
    сессии UTC. Его задаёт create_spark.
    """
    zone = spark.conf.get("spark.sql.session.timeZone")
    if zone != "UTC":
        raise IngestError(
            f"часовой пояс сессии {zone}, а нужен UTC; создавайте сессию через create_spark"
        )


def check_months(months: list[Month]) -> None:
    """Список месяцев не должен быть пустым и не должен содержать повторов.

    Месяц, указанный дважды, попал бы в результат read_trips два раза.
    """
    if not months:
        raise IngestError("не задан ни один месяц")
    labels = [format_month(month) for month in months]
    repeated = sorted({label for label in labels if labels.count(label) > 1})
    if repeated:
        raise IngestError(f"месяцы указаны больше одного раза: {', '.join(repeated)}")


def read_source(spark: SparkSession, cfg: Config, year: int, month: int) -> tuple[DataFrame, str]:
    """Читает месячный файл как есть, схемой его варианта. Возвращает данные и имя варианта."""
    label = format_month((year, month))
    path = cfg.raw_trips_path(year, month)
    if not storage.exists(spark, path):
        raise IngestError(
            f"{label}: нет файла {path}; "
            f"загрузите его командой python -m src.etl.download --months {label}"
        )
    try:
        # Без схемы читаются только метаданные файла: так мы узнаём, какой это вариант.
        file_schema = spark.read.parquet(path).schema
    except Exception as error:  # файл повреждён или записан типами, которых Spark не знает
        raise IngestError(
            f"{label}: файл {path} не читается как Parquet: {error_summary(error)}"
        ) from None
    try:
        variant = detect_variant(file_schema)
    except IngestError as error:
        raise IngestError(f"{label}: {error}") from None
    return spark.read.schema(SOURCE_SCHEMAS[variant]).parquet(path), variant


def to_unified(frame: DataFrame, year: int, month: int) -> DataFrame:
    """Приводит месячный файл к единой схеме и добавляет период файла."""
    source_names = {unified_name(name): name for name in frame.columns}
    columns = [
        F.col(source_names[field.name]).cast(field.dataType).alias(field.name)
        for field in TRIP_FIELDS
    ]
    # Период берётся из имени файла, а не из времени посадки: в каждом файле есть строки
    # с датами из других месяцев и лет. Их отбрасывает шаг очистки, и для этого нужно знать,
    # из какого файла пришла строка.
    return frame.select(
        *columns,
        F.lit(year).cast("int").alias("year"),
        F.lit(month).cast("int").alias("month"),
    )


def read_month(spark: SparkSession, cfg: Config, year: int, month: int) -> DataFrame:
    """Поездки одного месячного файла в единой схеме."""
    require_utc(spark)
    frame, _ = read_source(spark, cfg, year, month)
    return to_unified(frame, year, month)


def read_trips(spark: SparkSession, cfg: Config, months: list[Month] | None = None) -> DataFrame:
    """Поездки за указанные месяцы (по умолчанию — все месяцы профиля) в единой схеме."""
    months = cfg.months if months is None else months
    check_months(months)
    frames = [read_month(spark, cfg, year, month) for year, month in months]
    return reduce(DataFrame.unionByName, frames)


# --- Манифест загрузки ---


def zoned_time_columns(schema: list[dict]) -> list[str]:
    """Колонки, в которых время записано с часовым поясом, по типам из манифеста.

    По схеме, которую показывает Spark 3.3, такое время не отличить от времени без пояса,
    и файл прочитался бы без ошибок. Но час и день недели в нём означали бы время по UTC,
    а не местное нью-йоркское. Манифест хранит типы колонок так, как их видит pyarrow,
    и пояс там виден.
    """
    return [f"{column['name']} {column['type']}" for column in schema if "tz=" in column["type"]]


def row_count(value) -> int:
    """Число строк из манифеста. Всё, кроме целого числа, означает повреждённый манифест."""
    if type(value) is not int:
        raise TypeError("число строк должно быть целым")
    return value


def load_manifest(spark: SparkSession, cfg: Config) -> tuple[dict[str, dict], int | None]:
    """Читает raw/manifest.json, который ведёт шаг загрузки.

    Возвращает то, что нужно для сверки: по каждому месяцу — число строк файла и колонки
    времени с часовым поясом, и число строк справочника зон (None, если он не загружен).
    """
    path = cfg.raw_manifest_path
    try:
        text = storage.read_text(spark, path) if storage.exists(spark, path) else None
    except Exception as error:  # нет ключей, нет прав на бакет или нет самого бакета
        raise IngestError(f"нет доступа к {path}: {error_summary(error)}") from None
    if text is None:
        raise IngestError(
            f"нет файла {path}; сначала загрузите данные командой python -m src.etl.download"
        )
    try:
        manifest = json.loads(text)
        files = {
            entry["month"]: {
                "rows": row_count(entry["rows"]),
                "time_with_zone": zoned_time_columns(entry["schema"]),
            }
            for entry in manifest.get("files") or []
        }
        zones = manifest.get("zones")
        zones_rows = row_count(zones["rows"]) if zones else None
    except (ValueError, KeyError, TypeError, AttributeError):
        raise IngestError(
            f"файл {path} повреждён; удалите его и загрузите данные заново "
            "командой python -m src.etl.download"
        ) from None
    return files, zones_rows


# --- Проверка прочитанного ---


def month_profile(frame: DataFrame, year: int, month: int) -> DataFrame:
    """Показатели месячного файла одной строкой.

    Считаются по данным, прочитанным схемой варианта, до приведения типов:
      - число строк, число заполненных значений в каждой колонке и число строк, где пропущено
        хотя бы одно значение;
      - для колонок, которые становятся int, — сколько значений изменилось бы при приведении
        (дробные, NaN, не помещающиеся в int): без режима ANSI cast портит их молча;
      - границы времени посадки и число строк с посадкой вне месяца файла.
    """
    source_names = {unified_name(name): name for name in frame.columns}
    pickup = F.col(source_names["pickup_datetime"])
    pickup_period = F.year(pickup) * 100 + F.month(pickup)
    file_period = year * 100 + month

    metrics = [
        F.count(F.lit(1)).alias("rows"),
        F.date_format(F.min(pickup), TIME_FORMAT).alias("pickup_min"),
        F.date_format(F.max(pickup), TIME_FORMAT).alias("pickup_max"),
        F.count(F.when(pickup_period < file_period, 1)).alias("before_month"),
        F.count(F.when(pickup_period > file_period, 1)).alias("after_month"),
    ]
    for field in TRIP_FIELDS:
        source = F.col(source_names[field.name])
        metrics.append(F.count(source).alias(f"filled_{field.name}"))
        if field.name in INT_COLUMNS:
            converted = source.cast(field.dataType)
            changed = source.isNotNull() & (converted.isNull() | (converted != source))
            metrics.append(F.count(F.when(changed, 1)).alias(f"changed_{field.name}"))
    has_null = reduce(lambda left, right: left | right, [F.col(c).isNull() for c in frame.columns])
    metrics.append(F.count(F.when(has_null, 1)).alias("rows_with_nulls"))

    return frame.agg(*metrics).withColumn("month", F.lit(format_month((year, month))))


def month_entry(profile: dict, variant: str, manifest_entry: dict | None) -> dict:
    """Запись отчёта об одном месяце: показатели файла и то, что о нём сказано в манифесте."""
    manifest_entry = manifest_entry or {}
    rows = profile["rows"]
    return {
        "month": profile["month"],
        "variant": variant,
        "rows": rows,
        "manifest_rows": manifest_entry.get("rows"),
        "pickup_min": profile["pickup_min"],
        "pickup_max": profile["pickup_max"],
        "before_month": profile["before_month"],
        "after_month": profile["after_month"],
        "rows_with_nulls": profile["rows_with_nulls"],
        "nulls": {field.name: rows - profile[f"filled_{field.name}"] for field in TRIP_FIELDS},
        "cast_changes": {name: profile[f"changed_{name}"] for name in INT_COLUMNS},
        "time_with_zone": manifest_entry.get("time_with_zone", []),
    }


def find_problems(months: list[dict]) -> list[str]:
    """Расхождения, при которых прочитанным данным нельзя доверять.

    Содержимое поездок здесь не оценивается: отрицательные суммы, пропуски и даты вне месяца
    попадают в отчёт как есть, ими занимается шаг очистки.
    """
    problems = []
    for entry in months:
        label, rows = entry["month"], entry["rows"]
        if rows == 0:
            problems.append(f"{label}: в файле нет строк")
        if entry["manifest_rows"] is None:
            problems.append(f"{label}: месяца нет в manifest.json, сверить число строк не с чем")
        elif rows != entry["manifest_rows"]:
            problems.append(
                f"{label}: прочитано {rows} строк, в manifest.json {entry['manifest_rows']}"
            )
        if entry["time_with_zone"]:
            problems.append(
                f"{label}: время записано с часовым поясом ({', '.join(entry['time_with_zone'])}),"
                " а должно быть местным временем без пояса"
            )
        changed = [f"{name} ({count})" for name, count in entry["cast_changes"].items() if count]
        if changed:
            problems.append(
                f"{label}: значения не приводятся к int без потерь: {', '.join(changed)}"
            )
    return problems


# --- Справочник зон ---


def zones_stats(zones: DataFrame) -> dict:
    """Показатели справочника. Здесь CSV разбирается целиком, и ошибки разбора всплывают тут."""
    name_missing = (
        F.col("borough").isNull() | F.col("zone").isNull() | F.col("service_zone").isNull()
    )
    try:
        row = zones.agg(
            F.count(F.lit(1)).alias("rows"),
            F.countDistinct("location_id").alias("distinct_ids"),
            F.count(F.when(F.col("location_id").isNull(), 1)).alias("empty_ids"),
            F.count(F.when(name_missing, 1)).alias("empty_names"),
        ).first()
    except Exception as error:  # заголовок не совпал со схемой или значение не разбирается
        raise IngestError(f"справочник зон не читается: {error_summary(error)}") from None
    return row.asDict()


def zones_problems(stats: dict, manifest_rows: int | None) -> list[str]:
    """Причины, по которым справочник зон нельзя записывать в Parquet."""
    rows = stats["rows"]
    problems = []
    if rows == 0:
        problems.append("в файле нет строк")
    if manifest_rows is None:
        problems.append("справочника нет в manifest.json, сверить число строк не с чем")
    elif rows != manifest_rows:
        problems.append(f"прочитано {rows} строк, в manifest.json {manifest_rows}")
    if stats["empty_ids"]:
        problems.append(f"строк без идентификатора зоны: {stats['empty_ids']}")
    if stats["distinct_ids"] != rows - stats["empty_ids"]:
        problems.append("идентификаторы зон повторяются")
    if stats["empty_names"]:
        problems.append(f"строк с пропуском в названии: {stats['empty_names']}")
    return problems


def convert_zones(spark: SparkSession, cfg: Config, manifest_rows: int | None) -> dict:
    """Переводит справочник зон из CSV в Parquet и возвращает его показатели.

    Parquet перезаписывается только после того, как CSV разобран целиком и прошёл проверки:
    перезапись начинается с удаления прежнего результата, и после негодного файла следующие
    шаги остались бы без справочника.
    """
    source, target = cfg.raw_zones_path, cfg.zones_path
    if not storage.exists(spark, source):
        raise IngestError(
            f"справочник зон: нет файла {source}; "
            "загрузите данные командой python -m src.etl.download"
        )

    zones = (
        spark.read.schema(ZONES_SOURCE_SCHEMA)
        .option("header", "true")
        # Заголовок обязан совпасть со схемой, а строка, которая не разбирается, — ошибка.
        # С настройками по умолчанию Spark в обоих случаях молча подставил бы null.
        .option("enforceSchema", "false")
        .option("mode", "FAILFAST")
        .csv(source)
    )
    # Значения не меняются. «N/A» в названиях — это текст из справочника, а не пропуск.
    zones = zones.select(
        *[F.col(name).alias(ZONES_RENAMES.get(name, name)) for name in zones.columns]
    ).cache()
    try:
        stats = zones_stats(zones)
        problems = zones_problems(stats, manifest_rows)
        if problems:
            raise IngestError("справочник зон не записан: " + "; ".join(problems))
        zones.write.mode("overwrite").parquet(target)
    finally:
        zones.unpersist()

    stats.update(
        path=target,
        manifest_rows=manifest_rows,
        csv_bytes=storage.size(spark, source),
        parquet_bytes=storage.size(spark, target),
    )
    return stats


# --- Запуск шага ---


def run_ingest(spark: SparkSession, cfg: Config, months: list[Month]) -> dict:
    """Проверяет чтение указанных месяцев, переводит справочник зон в Parquet и пишет отчёт.

    Отчёт описывает только этот запуск: статус «ok» в нём всегда относится ко всем
    перечисленным в нём месяцам.
    """
    started = time.time()
    report_path = cfg.report_path(REPORT_NAME)
    try:
        # Прежний отчёт удаляется первым делом: если проверка оборвётся, старого отчёта
        # со статусом «ok» рядом с данными не останется.
        storage.delete(spark, report_path)
    except Exception as error:  # нет ключей, нет прав на бакет или нет самого бакета
        raise IngestError(f"нет доступа к {report_path}: {error_summary(error)}") from None
    check_months(months)
    require_utc(spark)
    manifest_files, zones_rows = load_manifest(spark, cfg)

    # Сначала определяем вариант каждого файла: о незнакомой схеме узнаём до чтения данных.
    # Ошибка в одном файле не мешает проверить остальные.
    problems, variants, profiles = [], {}, []
    for year, month in months:
        try:
            frame, variant = read_source(spark, cfg, year, month)
        except IngestError as error:
            problems.append(str(error))
            continue
        variants[format_month((year, month))] = variant
        profiles.append(month_profile(frame, year, month))

    # Показатели всех месяцев считаются одним запросом: Spark читает файлы параллельно.
    entries = []
    if profiles:
        for row in reduce(DataFrame.unionByName, profiles).collect():
            profile = row.asDict()
            label = profile["month"]
            entries.append(month_entry(profile, variants[label], manifest_files.get(label)))
    entries.sort(key=lambda entry: entry["month"])
    problems += find_problems(entries)

    try:
        zones = convert_zones(spark, cfg, zones_rows)
    except IngestError as error:
        zones = None
        problems.append(str(error))

    report = {
        "status": "failed" if problems else "ok",
        "problems": problems,
        "updated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "run": {
            "env": cfg.env,
            "months": [format_month(month) for month in months],
            "spark": spark.version,
            "python": platform.python_version(),
            "seconds": round(time.time() - started, 1),
        },
        "totals": {"files": len(entries), "rows": sum(entry["rows"] for entry in entries)},
        "variants": {
            variant: [entry["month"] for entry in entries if entry["variant"] == variant]
            for variant in SOURCE_SCHEMAS
        },
        "schema_mapping": schema_mapping(),
        "zones": zones,
        "months": entries,
    }
    storage.write_text(spark, report_path, json.dumps(report, ensure_ascii=False, indent=2))
    return report


def print_summary(cfg: Config, report: dict) -> None:
    for entry in report["months"]:
        line = f"{entry['month']}  {entry['variant']}  {format_int(entry['rows']):>11} строк"
        if entry["rows"]:
            outside = entry["before_month"] + entry["after_month"]
            line += (
                f"  с пропусками: {format_int(entry['rows_with_nulls']):>9}"
                f"  вне месяца: {outside:>5}"
                f"  посадка {entry['pickup_min']} … {entry['pickup_max']}"
            )
        print(line)

    zones = report["zones"]
    if zones:
        print(f"Справочник зон: {zones['rows']} строк, Parquet в {zones['path']}")
    totals = report["totals"]
    print(
        f"Всего прочитано: файлов {totals['files']}, строк {format_int(totals['rows'])}; "
        f"время проверки {report['run']['seconds']} с"
    )
    print(f"Отчёт: {cfg.report_path(REPORT_NAME)}")

    if report["problems"]:
        print(f"\nПроблем: {len(report['problems'])}")
        for problem in report["problems"]:
            print(f"  {problem}")
    else:
        print("Прочитанное совпадает с manifest.json, потерь при приведении типов нет.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Чтение слоя raw и проверка единой схемы")
    add_common_args(parser)
    add_months_arg(parser)
    args = parser.parse_args()

    cfg = load_config(args.config, args.env)
    months = selected_months(args, cfg)
    spark = create_spark(cfg, "farecast-ingest")
    print(
        f"Профиль: {cfg.env}; месяцев: {len(months)}; Spark {spark.version}; "
        f"откуда: {cfg.path('raw')}"
    )
    try:
        report = run_ingest(spark, cfg, months)
    except IngestError as error:
        sys.exit(f"Ошибка: {error}")
    finally:
        spark.stop()

    print_summary(cfg, report)
    if report["problems"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
