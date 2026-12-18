"""Схемы данных TLC: два варианта исходных файлов и единая схема проекта.

Используемые библиотеки: pyspark (только описание типов, сессия Spark здесь не нужна).

Месячные файлы поездок на сайте TLC существуют в двух вариантах:
  - v1 — файлы 2022-01…2023-01;
  - v2 — файлы начиная с 2023-02.
Между вариантами изменился тип пяти колонок и название одной (airport_fee стала Airport_fee).

Одной схемой оба варианта прочитать нельзя. Parquet хранит физический тип колонки, и Spark
не читает INT64 как int, INT32 как bigint, а DOUBLE как целое число: чтение завершается ошибкой.
Поэтому у каждого варианта своя схема чтения, в точности повторяющая файл, а к единой схеме
данные приводятся уже после чтения (src/etl/ingest.py).
"""

from __future__ import annotations

from pyspark.sql.types import (
    DoubleType,
    IntegerType,
    LongType,
    StringType,
    StructField,
    StructType,
    TimestampType,
)

# Схемы чтения. Имена колонок записаны точно так же, как в файлах.
SOURCE_SCHEMAS = {
    "v1": StructType(
        [
            StructField("VendorID", LongType()),
            StructField("tpep_pickup_datetime", TimestampType()),
            StructField("tpep_dropoff_datetime", TimestampType()),
            StructField("passenger_count", DoubleType()),
            StructField("trip_distance", DoubleType()),
            StructField("RatecodeID", DoubleType()),
            StructField("store_and_fwd_flag", StringType()),
            StructField("PULocationID", LongType()),
            StructField("DOLocationID", LongType()),
            StructField("payment_type", LongType()),
            StructField("fare_amount", DoubleType()),
            StructField("extra", DoubleType()),
            StructField("mta_tax", DoubleType()),
            StructField("tip_amount", DoubleType()),
            StructField("tolls_amount", DoubleType()),
            StructField("improvement_surcharge", DoubleType()),
            StructField("total_amount", DoubleType()),
            StructField("congestion_surcharge", DoubleType()),
            StructField("airport_fee", DoubleType()),
        ]
    ),
    "v2": StructType(
        [
            StructField("VendorID", IntegerType()),
            StructField("tpep_pickup_datetime", TimestampType()),
            StructField("tpep_dropoff_datetime", TimestampType()),
            StructField("passenger_count", LongType()),
            StructField("trip_distance", DoubleType()),
            StructField("RatecodeID", LongType()),
            StructField("store_and_fwd_flag", StringType()),
            StructField("PULocationID", IntegerType()),
            StructField("DOLocationID", IntegerType()),
            StructField("payment_type", LongType()),
            StructField("fare_amount", DoubleType()),
            StructField("extra", DoubleType()),
            StructField("mta_tax", DoubleType()),
            StructField("tip_amount", DoubleType()),
            StructField("tolls_amount", DoubleType()),
            StructField("improvement_surcharge", DoubleType()),
            StructField("total_amount", DoubleType()),
            StructField("congestion_surcharge", DoubleType()),
            StructField("Airport_fee", DoubleType()),
        ]
    ),
}

# Колонки, которые в единой схеме называются иначе, чем в файлах. Остальные имена не меняются.
RENAMES = {
    "VendorID": "vendor_id",
    "tpep_pickup_datetime": "pickup_datetime",
    "tpep_dropoff_datetime": "dropoff_datetime",
    "RatecodeID": "ratecode_id",
    "PULocationID": "pickup_location_id",
    "DOLocationID": "dropoff_location_id",
    "Airport_fee": "airport_fee",
}

# Период файла, из которого пришла строка. Берётся из имени файла, а не из времени посадки.
PERIOD_COLUMNS = ("year", "month")

# Единая схема поездок: с ней работают все шаги после чтения.
# Коды и идентификаторы — int, суммы и расстояние — double, время — timestamp.
TRIPS_SCHEMA = StructType(
    [
        StructField("vendor_id", IntegerType()),
        StructField("pickup_datetime", TimestampType()),
        StructField("dropoff_datetime", TimestampType()),
        StructField("passenger_count", IntegerType()),
        StructField("trip_distance", DoubleType()),
        StructField("ratecode_id", IntegerType()),
        StructField("store_and_fwd_flag", StringType()),
        StructField("pickup_location_id", IntegerType()),
        StructField("dropoff_location_id", IntegerType()),
        StructField("payment_type", IntegerType()),
        StructField("fare_amount", DoubleType()),
        StructField("extra", DoubleType()),
        StructField("mta_tax", DoubleType()),
        StructField("tip_amount", DoubleType()),
        StructField("tolls_amount", DoubleType()),
        StructField("improvement_surcharge", DoubleType()),
        StructField("total_amount", DoubleType()),
        StructField("congestion_surcharge", DoubleType()),
        StructField("airport_fee", DoubleType()),
        StructField("year", IntegerType()),
        StructField("month", IntegerType()),
    ]
)

# Справочник зон: схема чтения CSV (имена как в заголовке файла) и схема после перевода в Parquet.
ZONES_SOURCE_SCHEMA = StructType(
    [
        StructField("LocationID", IntegerType()),
        StructField("Borough", StringType()),
        StructField("Zone", StringType()),
        StructField("service_zone", StringType()),
    ]
)

ZONES_RENAMES = {"LocationID": "location_id", "Borough": "borough", "Zone": "zone"}

ZONES_SCHEMA = StructType(
    [
        StructField("location_id", IntegerType()),
        StructField("borough", StringType()),
        StructField("zone", StringType()),
        StructField("service_zone", StringType()),
    ]
)


# Очищенные поездки в слое processed: единая схема, длительность поездки и названия зон.
# Длительность нужна для анализа, в признаки модели она не входит: при заказе она неизвестна.
ZONE_NAME_COLUMNS = ("borough", "zone", "service_zone")

PROCESSED_TRIPS_SCHEMA = StructType(
    [field for field in TRIPS_SCHEMA.fields if field.name not in PERIOD_COLUMNS]
    + [StructField("duration_minutes", DoubleType())]
    + [
        StructField(f"{side}_{name}", StringType())
        for side in ("pickup", "dropoff")
        for name in ZONE_NAME_COLUMNS
    ]
    + [field for field in TRIPS_SCHEMA.fields if field.name in PERIOD_COLUMNS]
)


def unified_name(source_name: str) -> str:
    """Имя колонки исходного файла в единой схеме."""
    return RENAMES.get(source_name, source_name)


def schema_mapping() -> list[dict]:
    """Таблица для отчёта: как колонка называется и какой тип имеет в каждом варианте.

    В таблицу попадают только колонки, у которых имя или тип отличается между вариантами
    или от единой схемы.
    """
    rows = []
    for field in TRIPS_SCHEMA.fields:
        if field.name in PERIOD_COLUMNS:
            continue
        row = {"column": field.name, "type": field.dataType.simpleString()}
        for variant, schema in SOURCE_SCHEMAS.items():
            source = next(item for item in schema.fields if unified_name(item.name) == field.name)
            row[variant] = f"{source.name} {source.dataType.simpleString()}"
        unified = f"{row['column']} {row['type']}"
        if any(row[variant] != unified for variant in SOURCE_SCHEMAS):
            rows.append(row)
    return rows
