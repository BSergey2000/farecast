"""Проверки чтения слоя raw в Spark. Запуск: docker compose run --rm spark pytest

Исходные файлы для тестов пишет pyarrow с теми же типами колонок, что у настоящих файлов TLC
обоих вариантов.
"""

import json
import sys
from datetime import datetime
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from pyspark.sql import functions as F

from src.common import storage
from src.common.config import format_month, load_config
from src.etl import download, ingest
from src.etl.schemas import TRIPS_SCHEMA, ZONES_SCHEMA
from tests.test_config import CONFIG_PATH, write_config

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


def run_main(monkeypatch, spark, config_path, *arguments):
    """Запускает ingest.main() на общей сессии тестов: останавливать её нельзя."""
    monkeypatch.setattr(ingest, "create_spark", lambda cfg, app_name: spark)
    monkeypatch.setattr(spark, "stop", lambda: None)
    monkeypatch.setattr(
        sys, "argv", ["ingest", "--config", config_path, "--env", "local", *arguments]
    )
    ingest.main()


@pytest.fixture
def config_path(tmp_path):
    def change(data):
        data["profiles"]["local"]["root"] = (tmp_path / "data").as_posix()
        data["profiles"]["local"]["months"] = ["2023-01", "2023-02"]

    return write_config(tmp_path, change)


@pytest.fixture
def cfg(config_path):
    return load_config(config_path, "local")


@pytest.fixture
def raw(cfg):
    """Слой raw из двух месяцев в разных вариантах схемы, справочник зон и манифест."""
    january = [
        trip(),
        no_details(tpep_pickup_datetime=datetime(2023, 1, 31, 23, 59, 59)),
        trip(tpep_pickup_datetime=datetime(2008, 12, 31, 23, 1, 42)),  # раньше месяца файла
        trip(tpep_pickup_datetime=datetime(2023, 2, 1, 0, 56, 53)),  # позже месяца файла
    ]
    february = [
        trip(tpep_pickup_datetime=datetime(2023, 2, 10, 17, 5, 0), VendorID=1, airport_fee=1.75),
        no_details(tpep_pickup_datetime=datetime(2023, 2, 11, 9, 0, 0)),
        trip(tpep_pickup_datetime=datetime(2023, 3, 7, 13, 1, 28)),  # позже месяца файла
    ]
    write_trips(cfg, (2023, 1), "v1", january)
    write_trips(cfg, (2023, 2), "v2", february)
    write_zones(cfg)
    write_manifest(cfg, cfg.months)
    return cfg


# --- Чтение поездок ---


def test_both_variants_come_to_unified_schema(spark, raw):
    trips = ingest.read_trips(spark, raw)

    expected = [(field.name, field.dataType) for field in TRIPS_SCHEMA.fields]
    assert [(field.name, field.dataType) for field in trips.schema.fields] == expected

    rows = trips.orderBy("year", "month", "pickup_datetime").drop(
        "pickup_datetime", "dropoff_datetime"
    )
    rows = [row.asDict() for row in rows.collect()]
    assert [(row["year"], row["month"]) for row in rows] == [(2023, 1)] * 4 + [(2023, 2)] * 3
    assert [row["vendor_id"] for row in rows] == [2, 2, 2, 2, 1, 2, 2]
    # колонка называется по-разному в двух вариантах, значения не должны потеряться
    assert [row["airport_fee"] for row in rows] == [1.25, 1.25, None, 1.25, 1.75, None, 1.25]
    assert [row["passenger_count"] for row in rows] == [1, 1, None, 1, 1, None, 1]
    assert [row["payment_type"] for row in rows] == [1, 1, 0, 1, 1, 0, 1]
    assert rows[1]["pickup_location_id"] == 142 and rows[1]["dropoff_location_id"] == 236
    assert rows[1]["total_amount"] == 22.2 and rows[1]["store_and_fwd_flag"] == "N"


def test_time_is_read_as_written_in_the_file(spark, raw):
    trips = ingest.read_month(spark, raw, 2023, 1)
    row = (
        trips.where(F.col("pickup_datetime") == "2023-01-15 08:30:00")
        .select(
            F.date_format("pickup_datetime", "yyyy-MM-dd HH:mm:ss").alias("pickup"),
            F.date_format("dropoff_datetime", "yyyy-MM-dd HH:mm:ss").alias("dropoff"),
            F.hour("pickup_datetime").alias("hour"),
            F.dayofweek("pickup_datetime").alias("weekday"),
        )
        .first()
    )
    # 15 января 2023 года — воскресенье; в Spark воскресенье имеет номер 1
    assert row.asDict() == {
        "pickup": "2023-01-15 08:30:00",
        "dropoff": "2023-01-15 08:45:30",
        "hour": 8,
        "weekday": 1,
    }


def test_variant_is_detected_by_content_not_by_file_name(spark, cfg):
    write_trips(cfg, (2022, 5), "v2", [trip(tpep_pickup_datetime=datetime(2022, 5, 3, 12, 0, 0))])

    frame, variant = ingest.read_source(spark, cfg, 2022, 5)

    assert variant == "v2"
    assert frame.count() == 1


def test_unknown_schema_is_not_read(spark, cfg):
    write_trips(cfg, (2023, 1), "v2", [trip()], extra_column="cbd_congestion_fee")

    with pytest.raises(ingest.IngestError, match="2023-01: неизвестная схема.*cbd_congestion_fee"):
        ingest.read_month(spark, cfg, 2023, 1)


def test_missing_file_is_reported(spark, cfg):
    with pytest.raises(ingest.IngestError, match="2023-01: нет файла"):
        ingest.read_trips(spark, cfg)


def test_session_time_zone_must_be_utc(spark, raw):
    spark.conf.set("spark.sql.session.timeZone", "America/New_York")
    try:
        with pytest.raises(ingest.IngestError, match="нужен UTC"):
            ingest.read_trips(spark, raw)
        with pytest.raises(ingest.IngestError, match="нужен UTC"):
            ingest.run_ingest(spark, raw, raw.months)
    finally:
        spark.conf.set("spark.sql.session.timeZone", "UTC")


def test_repeated_or_missing_months_are_rejected(spark, raw):
    with pytest.raises(ingest.IngestError, match="больше одного раза: 2023-01"):
        ingest.read_trips(spark, raw, [(2023, 1), (2023, 1)])
    with pytest.raises(ingest.IngestError, match="не задан ни один месяц"):
        ingest.read_trips(spark, raw, [])
    with pytest.raises(ingest.IngestError, match="не задан ни один месяц"):
        ingest.run_ingest(spark, raw, [])
    with pytest.raises(ingest.IngestError, match="больше одного раза: 2023-02"):
        ingest.run_ingest(spark, raw, [(2023, 1), (2023, 2), (2023, 2)])


def test_dates_before_1900_are_read_as_written(spark, cfg):
    # без настройки datetimeRebaseModeInRead из create_spark такое чтение завершается ошибкой
    old = datetime(1899, 12, 31, 23, 59, 59)
    write_trips(cfg, (2023, 1), "v1", [trip(tpep_pickup_datetime=old)])

    frame, _ = ingest.read_source(spark, cfg, 2023, 1)

    assert ingest.month_profile(frame, 2023, 1).first()["pickup_min"] == "1899-12-31 23:59:59"


# --- Проверка прочитанного и отчёт ---


def test_run_ingest_checks_months_and_writes_report(spark, raw):
    report = ingest.run_ingest(spark, raw, raw.months)

    assert report["status"] == "ok" and report["problems"] == []
    assert report["totals"] == {"files": 2, "rows": 7}
    assert report["variants"] == {"v1": ["2023-01"], "v2": ["2023-02"]}

    january, february = report["months"]
    assert (january["rows"], january["manifest_rows"]) == (4, 4)
    assert (january["before_month"], january["after_month"]) == (1, 1)
    assert january["rows_with_nulls"] == 1
    assert january["pickup_min"] == "2008-12-31 23:01:42"
    assert january["pickup_max"] == "2023-02-01 00:56:53"
    assert {name for name, count in january["nulls"].items() if count} == {
        "passenger_count",
        "ratecode_id",
        "store_and_fwd_flag",
        "congestion_surcharge",
        "airport_fee",
    }
    assert set(january["cast_changes"].values()) == {0}
    assert january["time_with_zone"] == []
    assert (february["before_month"], february["after_month"]) == (0, 1)
    assert february["nulls"]["airport_fee"] == 1

    saved = json.loads(Path(raw.report_path("ingest")).read_text(encoding="utf-8"))
    assert saved == report


def test_report_describes_the_last_run_only(spark, raw):
    change_manifest(raw, lambda manifest: manifest["files"][0].update(rows=5))
    assert ingest.run_ingest(spark, raw, [(2023, 1)])["status"] == "failed"

    report = ingest.run_ingest(spark, raw, [(2023, 2)])

    # статус относится ко всем месяцам отчёта: январь с расхождением в него не попадает
    assert report["status"] == "ok"
    assert report["run"]["months"] == ["2023-02"]
    assert [entry["month"] for entry in report["months"]] == ["2023-02"]
    assert report["totals"] == {"files": 1, "rows": 3}
    saved = json.loads(Path(raw.report_path("ingest")).read_text(encoding="utf-8"))
    assert saved == report


def test_previous_report_is_removed_when_run_stops(spark, raw):
    ingest.run_ingest(spark, raw, raw.months)
    assert Path(raw.report_path("ingest")).is_file()
    Path(raw.raw_manifest_path).unlink()

    with pytest.raises(ingest.IngestError):
        ingest.run_ingest(spark, raw, raw.months)
    # отчёт прошлого запуска со статусом «ok» не остаётся лежать после неудачного
    assert not Path(raw.report_path("ingest")).exists()


def test_months_are_reported_in_calendar_order(spark, raw):
    report = ingest.run_ingest(spark, raw, [(2023, 2), (2023, 1)])

    assert report["status"] == "ok"
    assert report["run"]["months"] == ["2023-02", "2023-01"]
    assert [entry["month"] for entry in report["months"]] == ["2023-01", "2023-02"]


def test_gap_in_any_column_is_counted(spark, raw):
    # в каждой строке пропущено значение одной колонки, у каждой строки — своей
    columns = list(trip())
    write_trips(raw, (2023, 1), "v1", [trip()] + [trip(**{name: None}) for name in columns])
    write_manifest(raw, raw.months)

    report = ingest.run_ingest(spark, raw, raw.months)

    january = report["months"][0]
    assert report["status"] == "ok"
    assert (january["rows"], january["rows_with_nulls"]) == (20, 19)
    assert set(january["nulls"].values()) == {1}


def test_values_changed_by_cast_stop_the_step(spark, raw):
    rows = [trip(passenger_count=1.5), trip(VendorID=3_000_000_000), trip(RatecodeID=float("nan"))]
    write_trips(raw, (2023, 1), "v1", rows)
    write_manifest(raw, raw.months)

    report = ingest.run_ingest(spark, raw, raw.months)

    assert report["status"] == "failed"
    january = report["months"][0]
    assert january["cast_changes"]["passenger_count"] == 1
    assert january["cast_changes"]["vendor_id"] == 1
    assert january["cast_changes"]["ratecode_id"] == 1
    assert january["cast_changes"]["payment_type"] == 0
    assert len(report["problems"]) == 1
    assert "passenger_count (1)" in report["problems"][0]
    assert "vendor_id (1)" in report["problems"][0]


def test_values_out_of_int_range_stop_the_step(spark, raw):
    # Во втором варианте счётчики лежат в int64. Число, которое не помещается в int,
    # приведение типа молча превратило бы в другое.
    write_trips(raw, (2023, 2), "v2", [trip(passenger_count=3_000_000_000), trip()])
    write_manifest(raw, raw.months)

    report = ingest.run_ingest(spark, raw, raw.months)

    assert report["problems"] == [
        "2023-02: значения не приводятся к int без потерь: passenger_count (1)"
    ]


def test_row_count_mismatch_stops_the_step(spark, raw):
    change_manifest(raw, lambda manifest: manifest["files"][1].update(rows=4))

    report = ingest.run_ingest(spark, raw, raw.months)

    assert report["status"] == "failed"
    assert report["problems"] == ["2023-02: прочитано 3 строк, в manifest.json 4"]


def test_extra_rows_in_file_stop_the_step(spark, raw):
    change_manifest(raw, lambda manifest: manifest["files"][1].update(rows=2))

    report = ingest.run_ingest(spark, raw, raw.months)

    assert report["problems"] == ["2023-02: прочитано 3 строк, в manifest.json 2"]


def test_missing_month_is_reported_and_totals_count_only_read_files(spark, raw):
    Path(raw.raw_trips_path(2023, 2)).unlink()

    report = ingest.run_ingest(spark, raw, raw.months)

    assert report["status"] == "failed"
    assert len(report["problems"]) == 1
    assert report["problems"][0].startswith("2023-02: нет файла")
    assert report["totals"] == {"files": 1, "rows": 4}
    assert report["variants"] == {"v1": ["2023-01"], "v2": []}


def test_file_without_rows_stops_the_step(spark, raw):
    write_trips(raw, (2023, 2), "v2", [])
    write_manifest(raw, raw.months)

    report = ingest.run_ingest(spark, raw, raw.months)

    assert report["problems"] == ["2023-02: в файле нет строк"]
    assert report["months"][1]["pickup_min"] is None


def test_time_with_zone_stops_the_step(spark, raw):
    write_trips(raw, (2023, 1), "v1", [trip()], time_zone="UTC")
    write_manifest(raw, raw.months)

    report = ingest.run_ingest(spark, raw, raw.months)

    assert report["status"] == "failed"
    assert len(report["problems"]) == 1 and "с часовым поясом" in report["problems"][0]
    assert report["months"][0]["time_with_zone"] == [
        "tpep_pickup_datetime timestamp[us, tz=UTC]",
        "tpep_dropoff_datetime timestamp[us, tz=UTC]",
    ]


def test_problem_in_one_month_does_not_hide_others(spark, raw):
    write_trips(raw, (2023, 2), "v2", [trip()], extra_column="cbd_congestion_fee")

    report = ingest.run_ingest(spark, raw, raw.months)

    assert report["status"] == "failed"
    assert len(report["problems"]) == 1 and "cbd_congestion_fee" in report["problems"][0]
    assert [entry["month"] for entry in report["months"]] == ["2023-01"]


@pytest.mark.parametrize("content", [b"", b"this is not a parquet file"], ids=["empty", "garbage"])
def test_unreadable_file_is_reported_and_other_months_are_checked(spark, raw, content):
    Path(raw.raw_trips_path(2023, 2)).write_bytes(content)

    report = ingest.run_ingest(spark, raw, raw.months)

    assert report["status"] == "failed"
    assert len(report["problems"]) == 1
    assert report["problems"][0].startswith("2023-02: файл ")
    assert "не читается как Parquet" in report["problems"][0]
    assert [entry["month"] for entry in report["months"]] == ["2023-01"]


# --- Манифест ---


def test_manifest_is_required(spark, raw):
    Path(raw.raw_manifest_path).unlink()

    with pytest.raises(ingest.IngestError, match="нет файла .*manifest.json"):
        ingest.run_ingest(spark, raw, raw.months)


@pytest.mark.parametrize(
    "text",
    [
        '{"files": [',
        "[]",
        '{"files": 5}',
        '{"files": [{"rows": 3, "schema": []}]}',
        '{"files": [{"month": "2023-01", "rows": "3", "schema": []}]}',
        '{"files": [{"month": "2023-01", "rows": true, "schema": []}]}',
        '{"files": [{"month": "2023-01", "rows": 3, "schema": [{"name": "VendorID"}]}]}',
        '{"zones": 5}',
        '{"zones": {"rows": 265.5}}',
    ],
    ids=[
        "not_json",
        "list",
        "files_is_number",
        "entry_without_month",
        "rows_is_text",
        "rows_is_flag",
        "column_without_type",
        "zones_is_number",
        "zones_rows_is_fraction",
    ],
)
def test_broken_manifest_is_reported(spark, raw, text):
    Path(raw.raw_manifest_path).write_text(text, encoding="utf-8")

    with pytest.raises(ingest.IngestError, match="manifest.json повреждён"):
        ingest.run_ingest(spark, raw, raw.months)


def test_manifest_without_entries_gives_problems(spark, raw):
    Path(raw.raw_manifest_path).write_text('{"files": null, "zones": null}', encoding="utf-8")

    report = ingest.run_ingest(spark, raw, raw.months)

    assert report["status"] == "failed"
    assert len(report["problems"]) == 3  # два месяца и справочник зон
    assert all("manifest.json" in problem for problem in report["problems"])


# --- Справочник зон ---


def test_zones_are_converted_to_parquet(spark, raw):
    report = ingest.run_ingest(spark, raw, raw.months)

    zones = spark.read.parquet(raw.zones_path)
    assert [(field.name, field.dataType) for field in zones.schema.fields] == [
        (field.name, field.dataType) for field in ZONES_SCHEMA.fields
    ]
    rows = [tuple(row) for row in zones.orderBy("location_id").collect()]
    assert rows == [
        (1, "EWR", "Newark Airport", "EWR"),
        (142, "Manhattan", "Lincoln Square East", "Yellow Zone"),
        (264, "Unknown", "N/A", "N/A"),
        (265, "N/A", "Outside of NYC", "N/A"),
    ]
    assert report["zones"]["rows"] == 4 and report["zones"]["manifest_rows"] == 4
    assert report["zones"]["csv_bytes"] == len(ZONES_CSV.encode("utf-8"))
    # размер каталога — сумма размеров файлов данных, без служебных .crc
    files = [path for path in Path(raw.zones_path).iterdir() if not path.name.endswith(".crc")]
    assert report["zones"]["parquet_bytes"] == sum(path.stat().st_size for path in files)


def test_repeated_run_replaces_zones(spark, raw):
    ingest.run_ingest(spark, raw, raw.months)
    report = ingest.run_ingest(spark, raw, raw.months)

    # повторный запуск заменяет справочник, а не дописывает его
    assert report["status"] == "ok"
    assert spark.read.parquet(raw.zones_path).count() == 4


def test_missing_zones_file_is_reported_and_months_are_still_checked(spark, raw):
    Path(raw.raw_zones_path).unlink()

    report = ingest.run_ingest(spark, raw, raw.months)

    assert report["status"] == "failed"
    assert len(report["problems"]) == 1
    assert report["problems"][0].startswith("справочник зон: нет файла")
    assert report["zones"] is None
    assert report["totals"] == {"files": 2, "rows": 7}


def test_zones_with_unexpected_header_are_not_read(spark, raw):
    write_zones(raw, ZONES_CSV.replace('"Borough"', '"District"'))

    with pytest.raises(ingest.IngestError, match="справочник зон не читается.*District"):
        ingest.convert_zones(spark, raw, 4)
    assert not Path(raw.zones_path).exists()


def test_zones_with_broken_value_do_not_replace_good_ones(spark, raw):
    ingest.convert_zones(spark, raw, 4)
    write_zones(raw, ZONES_CSV.replace("142,", "сто сорок два,"))

    with pytest.raises(ingest.IngestError, match="справочник зон не читается"):
        ingest.convert_zones(spark, raw, 4)
    # справочник, записанный до этого, остался на месте
    assert spark.read.parquet(raw.zones_path).count() == 4


@pytest.mark.parametrize(
    "text, reason",
    [
        (ZONES_CSV.replace("264,", "142,"), "идентификаторы зон повторяются"),
        (ZONES_CSV.replace('264,"Unknown"', ',"Unknown"'), "строк без идентификатора зоны: 1"),
        (ZONES_CSV.replace('264,"Unknown"', "264,"), "строк с пропуском в названии: 1"),
        (ZONES_CSV.replace('"Newark Airport"', ""), "строк с пропуском в названии: 1"),
        (ZONES_CSV.replace('"Yellow Zone"', ""), "строк с пропуском в названии: 1"),
        (ZONES_CSV.split("\r\n")[0] + "\r\n", "в файле нет строк"),
    ],
    ids=["repeated_id", "empty_id", "empty_borough", "empty_zone", "empty_service_zone", "no_rows"],
)
def test_bad_zones_do_not_replace_good_ones(spark, raw, text, reason):
    ingest.convert_zones(spark, raw, 4)
    write_zones(raw, text)
    manifest_rows = download.csv_info(Path(raw.raw_zones_path))["rows"]

    with pytest.raises(ingest.IngestError, match=f"справочник зон не записан: {reason}"):
        ingest.convert_zones(spark, raw, manifest_rows)
    assert spark.read.parquet(raw.zones_path).count() == 4


def test_zones_problem_is_reported_and_months_are_still_checked(spark, raw):
    change_manifest(raw, lambda manifest: manifest["zones"].update(rows=5))

    report = ingest.run_ingest(spark, raw, raw.months)

    assert report["status"] == "failed"
    assert report["problems"] == ["справочник зон не записан: прочитано 4 строк, в manifest.json 5"]
    assert report["zones"] is None
    assert report["totals"] == {"files": 2, "rows": 7}
    assert not Path(raw.zones_path).exists()


# --- Запуск из командной строки ---


def test_main_prints_summary(spark, raw, config_path, monkeypatch, capsys):
    run_main(monkeypatch, spark, config_path)

    output = capsys.readouterr().out
    assert "Всего прочитано: файлов 2, строк 7" in output
    assert "Прочитанное совпадает с manifest.json" in output


def test_main_fails_when_problems_are_found(spark, raw, config_path, monkeypatch, capsys):
    write_trips(raw, (2023, 2), "v2", [trip()])  # в манифесте у этого файла три строки

    with pytest.raises(SystemExit) as exit_info:
        run_main(monkeypatch, spark, config_path, "--months", "2023-02")

    assert exit_info.value.code == 1
    assert "2023-02: прочитано 1 строк, в manifest.json 3" in capsys.readouterr().out


def test_main_reports_missing_manifest_in_one_line(spark, raw, config_path, monkeypatch):
    Path(raw.raw_manifest_path).unlink()

    with pytest.raises(SystemExit) as exit_info:
        run_main(monkeypatch, spark, config_path)

    assert str(exit_info.value.code).startswith("Ошибка: нет файла")


def test_main_checks_only_months_from_argument(spark, raw, config_path, monkeypatch, capsys):
    run_main(monkeypatch, spark, config_path, "--months", "2023-02")

    output = capsys.readouterr().out
    assert "месяцев: 1;" in output
    assert "Всего прочитано: файлов 1, строк 3" in output


def test_main_prints_summary_when_zones_are_not_written(
    spark, raw, config_path, monkeypatch, capsys
):
    write_zones(raw, ZONES_CSV.replace("264,", "142,"))  # идентификатор повторяется

    with pytest.raises(SystemExit) as exit_info:
        run_main(monkeypatch, spark, config_path)

    assert exit_info.value.code == 1
    output = capsys.readouterr().out
    assert "справочник зон не записан: идентификаторы зон повторяются" in output
    assert "Всего прочитано: файлов 2, строк 7" in output


def test_main_stops_the_session(spark, raw, config_path, monkeypatch):
    stops = []
    monkeypatch.setattr(ingest, "create_spark", lambda cfg, app_name: spark)
    monkeypatch.setattr(spark, "stop", lambda: stops.append("stop"))
    monkeypatch.setattr(sys, "argv", ["ingest", "--config", config_path, "--env", "local"])

    ingest.main()
    assert stops == ["stop"]

    # и при ошибке, после которой шаг завершается одной строкой
    Path(raw.raw_manifest_path).unlink()
    with pytest.raises(SystemExit):
        ingest.main()
    assert stops == ["stop", "stop"]


# --- Небольшие файлы и настоящие данные ---


def test_text_files_are_written_next_to_data(spark, tmp_path):
    path = (tmp_path / "reports" / "check.json").as_posix()
    text = json.dumps({"месяц": "2023-01", "строк": 3066766}, ensure_ascii=False, indent=2)

    assert not storage.exists(spark, path)
    storage.write_text(spark, path, text)
    storage.write_text(spark, path, text)  # повторная запись заменяет файл

    assert storage.exists(spark, path)
    assert storage.read_text(spark, path) == text
    assert Path(path).read_text(encoding="utf-8") == text
    assert storage.size(spark, path) == len(text.encode("utf-8"))
    # служебный файл .crc рядом не появляется
    assert [item.name for item in Path(path).parent.iterdir()] == ["check.json"]

    storage.delete(spark, path)
    storage.delete(spark, path)  # удалять то, чего нет, — не ошибка
    assert not storage.exists(spark, path)


def test_writing_text_keeps_checksums_for_data(spark, tmp_path):
    storage.write_text(spark, (tmp_path / "note.json").as_posix(), "{}")

    target = tmp_path / "frame"
    spark.range(3).write.parquet(target.as_posix())

    # контрольные суммы отключаются только на время записи текста: данные Spark пишет с ними
    assert [item.name for item in target.iterdir() if item.name.endswith(".crc")]


def test_local_sample_matches_reference_numbers(spark):
    """Настоящие файлы 2023-01 и 2023-02; эталон посчитан pyarrow независимо от Spark."""
    cfg = load_config(CONFIG_PATH, "local")
    if not all(Path(cfg.raw_trips_path(*month)).is_file() for month in cfg.months):
        pytest.skip("нет локального сэмпла: python -m src.etl.download")

    profiles = []
    for year, month in cfg.months:
        frame, variant = ingest.read_source(spark, cfg, year, month)
        profile = ingest.month_profile(frame, year, month).first().asDict()
        profiles.append(ingest.month_entry(profile, variant, None))

    january, february = profiles
    assert (january["variant"], january["rows"]) == ("v1", 3_066_766)
    assert (january["before_month"], january["after_month"]) == (38, 10)
    assert january["pickup_min"] == "2008-12-31 23:01:42"
    assert january["pickup_max"] == "2023-02-01 00:56:53"
    assert january["nulls"]["passenger_count"] == january["nulls"]["airport_fee"] == 71_743
    assert (january["rows_with_nulls"], february["rows_with_nulls"]) == (71_743, 76_817)
    assert (february["variant"], february["rows"]) == ("v2", 2_913_955)
    assert (february["before_month"], february["after_month"]) == (13, 42)
    assert february["pickup_max"] == "2023-03-07 13:01:28"
    assert february["nulls"]["ratecode_id"] == february["nulls"]["airport_fee"] == 76_817
    assert set(january["cast_changes"].values()) | set(february["cast_changes"].values()) == {0}
    assert ingest.read_trips(spark, cfg).count() == 5_980_721
