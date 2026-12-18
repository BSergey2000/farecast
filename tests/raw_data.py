"""Синтетический слой raw для тестов: файлы поездок, справочник зон и манифест.

Файлы поездок пишет pyarrow с теми же типами колонок, что у настоящих файлов TLC обоих вариантов.
"""

import json
from datetime import datetime
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from src.common.config import format_month
from src.etl import download

# Как в настоящем справочнике: значения в кавычках, строки заканчиваются на CRLF,
# «N/A» — обычный текст.
ZONES_CSV = (
    '"LocationID","Borough","Zone","service_zone"\r\n'
    '1,"EWR","Newark Airport","EWR"\r\n'
    '142,"Manhattan","Lincoln Square East","Yellow Zone"\r\n'
    '264,"Unknown","N/A","N/A"\r\n'
    '265,"N/A","Outside of NYC","N/A"\r\n'
)

MONEY_COLUMNS = [
    "fare_amount",
    "extra",
    "mta_tax",
    "tip_amount",
    "tolls_amount",
    "improvement_surcharge",
    "total_amount",
    "congestion_surcharge",
]


def arrow_schema(variant, time_zone=None):
    """Типы колонок как в файлах TLC: v1 — до 2023-01 включительно, v2 — с 2023-02."""
    ids = pa.int64() if variant == "v1" else pa.int32()
    counts = pa.float64() if variant == "v1" else pa.int64()
    text = pa.string() if variant == "v1" else pa.large_string()
    fee = "airport_fee" if variant == "v1" else "Airport_fee"
    time = pa.timestamp("us", tz=time_zone)
    return pa.schema(
        [
            ("VendorID", ids),
            ("tpep_pickup_datetime", time),
            ("tpep_dropoff_datetime", time),
            ("passenger_count", counts),
            ("trip_distance", pa.float64()),
            ("RatecodeID", counts),
            ("store_and_fwd_flag", text),
            ("PULocationID", ids),
            ("DOLocationID", ids),
            ("payment_type", pa.int64()),
            *[(name, pa.float64()) for name in MONEY_COLUMNS],
            (fee, pa.float64()),
        ]
    )


def trip(**changes):
    """Обычная поездка; отдельные значения меняются аргументами."""
    row = {
        "VendorID": 2,
        "tpep_pickup_datetime": datetime(2023, 1, 15, 8, 30, 0),
        "tpep_dropoff_datetime": datetime(2023, 1, 15, 8, 45, 30),
        "passenger_count": 1,
        "trip_distance": 2.5,
        "RatecodeID": 1,
        "store_and_fwd_flag": "N",
        "PULocationID": 142,
        "DOLocationID": 236,
        "payment_type": 1,
        "fare_amount": 14.2,
        "extra": 1.0,
        "mta_tax": 0.5,
        "tip_amount": 3.0,
        "tolls_amount": 0.0,
        "improvement_surcharge": 1.0,
        "total_amount": 22.2,
        "congestion_surcharge": 2.5,
        "airport_fee": 1.25,
    }
    row.update(changes)
    return row


def no_details(**changes):
    """Строка без пяти полей: так выглядят записи с payment_type = 0 в настоящих данных."""
    return trip(
        passenger_count=None,
        RatecodeID=None,
        store_and_fwd_flag=None,
        congestion_surcharge=None,
        airport_fee=None,
        payment_type=0,
        **changes,
    )


def write_trips(cfg, month, variant, rows, extra_column=None, time_zone=None):
    schema = arrow_schema(variant, time_zone)
    columns = {}
    for field in schema:
        key = "airport_fee" if field.name == "Airport_fee" else field.name
        columns[field.name] = [row[key] for row in rows]
    table = pa.Table.from_pydict(columns, schema=schema)
    if extra_column:
        table = table.append_column(extra_column, pa.array([0.0] * len(rows), pa.float64()))
    path = Path(cfg.raw_trips_path(*month))
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path)


def write_zones(cfg, text=ZONES_CSV):
    path = Path(cfg.raw_zones_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text.encode("utf-8"))


def write_manifest(cfg, months):
    """Манифест в том же виде, в каком его пишет download.py."""
    files = [
        {"month": format_month(month), **download.parquet_info(Path(cfg.raw_trips_path(*month)))}
        for month in months
    ]
    manifest = {"files": files, "zones": download.csv_info(Path(cfg.raw_zones_path))}
    Path(cfg.raw_manifest_path).write_text(json.dumps(manifest), encoding="utf-8")


def change_manifest(cfg, change):
    path = Path(cfg.raw_manifest_path)
    manifest = json.loads(path.read_text(encoding="utf-8"))
    change(manifest)
    path.write_text(json.dumps(manifest), encoding="utf-8")
