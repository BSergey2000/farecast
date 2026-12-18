"""Проверки шага очистки в Spark. Запуск: docker compose run --rm spark pytest

Слой raw собирается из двух синтетических месяцев: январь 2023 года (обучение, вариант v1)
и февраль (тест, вариант v2). В каждом месяце есть обычные поездки и строки, которые должно
отбросить ровно одно правило — первое из сработавших.
"""

import json
import sys
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from src.common.config import load_config
from src.common.steps import StepError
from src.etl import ingest, transform
from src.etl.schemas import PROCESSED_TRIPS_SCHEMA
from tests.raw_data import ZONES_CSV, no_details, trip, write_manifest, write_trips, write_zones
from tests.test_config import write_config

ZONES = ZONES_CSV + '236,"Manhattan","Upper East Side North","Yellow Zone"\r\n'


def ride(month, minute, distance=2.5, minutes=15.5, total=22.2, **changes):
    """Поездка 10-го числа месяца с заданными расстоянием, длительностью и стоимостью."""
    pickup = datetime(2023, month, 10, 8, 0) + timedelta(minutes=minute)
    return trip(
        tpep_pickup_datetime=pickup,
        tpep_dropoff_datetime=pickup + timedelta(minutes=minutes),
        trip_distance=distance,
        total_amount=total,
        **changes,
    )


def january_rows():
    normal = [ride(1, i, distance=1.0 + i, minutes=10 + i, total=10.0 + i) for i in range(10)]
    kept_without_details = no_details(
        tpep_pickup_datetime=datetime(2023, 1, 20, 9, 0),
        tpep_dropoff_datetime=datetime(2023, 1, 20, 9, 15, 30),
    )
    dropped = [
        trip(
            tpep_pickup_datetime=datetime(2022, 12, 31, 23, 50),
            tpep_dropoff_datetime=datetime(2023, 1, 1, 0, 5),
        ),  # outside_month
        ride(1, 20, payment_type=4, fare_amount=-14.2, total=-22.2),  # unpaid, хотя суммы < 0
        ride(1, 21, fare_amount=-1.0),  # bad_amount
        ride(1, 22, total=0.0),  # bad_amount
        ride(1, 23, distance=0.0),  # bad_distance
        ride(1, 24, minutes=0.5),  # bad_duration: короче минуты
        ride(1, 25, minutes=-5),  # bad_duration: высадка раньше посадки
        ride(1, 26, distance=9.0, minutes=5),  # bad_speed: 108 миль в час
        ride(1, 27, PULocationID=7),  # unknown_zone
    ]
    return normal + [kept_without_details] + dropped


def february_rows():
    normal = [ride(2, i, distance=1.0 + i, minutes=10 + i, total=10.0 + i) for i in range(5)]
    kept = [
        no_details(
            tpep_pickup_datetime=datetime(2023, 2, 11, 9, 0),
            tpep_dropoff_datetime=datetime(2023, 2, 11, 9, 12),
        ),
        ride(2, 13, passenger_count=0),
    ]
    # Пороги январские: расстояние 10, длительность 19 мин, стоимость 22.2
    outliers = [
        ride(2, 10, total=999.0),
        ride(2, 11, distance=12.0, minutes=30),
        ride(2, 12, distance=3.0, minutes=25),
    ]
    return normal + kept + outliers


EXPECTED_DROPPED = {
    "outside_month": 1,
    "unpaid": 1,
    "bad_amount": 2,
    "bad_distance": 1,
    "bad_duration": 2,
    "bad_speed": 1,
    "unknown_zone": 1,
    "outlier": 3,
}


@pytest.fixture
def config_path(tmp_path):
    def change(data):
        data["profiles"]["local"]["root"] = (tmp_path / "data").as_posix()
        data["profiles"]["local"]["months"] = ["2023-01", "2023-02"]
        data["profiles"]["local"]["split"] = {"train_end": "2023-01", "test_start": "2023-02"}

    return write_config(tmp_path, change)


@pytest.fixture
def checked(spark, config_path):
    """Слой raw, прошедший проверку чтения: справочник зон в Parquet и отчёт ingest «ok»."""
    cfg = load_config(config_path, "local")
    write_trips(cfg, (2023, 1), "v1", january_rows())
    write_trips(cfg, (2023, 2), "v2", february_rows())
    write_zones(cfg, ZONES)
    write_manifest(cfg, cfg.months)
    report = ingest.run_ingest(spark, cfg, cfg.months)
    assert report["status"] == "ok", report["problems"]
    return cfg


def read_output(spark, cfg):
    return spark.read.schema(PROCESSED_TRIPS_SCHEMA).parquet(cfg.trips_path)


def run_main(monkeypatch, spark, config_path):
    """Запускает transform.main() на общей сессии тестов: останавливать её нельзя."""
    monkeypatch.setattr(transform, "create_spark", lambda cfg, app_name: spark)
    monkeypatch.setattr(spark, "stop", lambda: None)
    monkeypatch.setattr(sys, "argv", ["transform", "--config", config_path, "--env", "local"])
    transform.main()


# --- Правила очистки ---


def test_each_rule_drops_its_rows(spark, checked):
    report = transform.run_transform(spark, checked, checked.months)

    assert report["dropped"] == EXPECTED_DROPPED
    assert report["totals"] == {
        "rows_in": 30,
        "rows_out": 18,
        "dropped": 12,
        "dropped_percent": 40.0,
    }
    january, february = report["months"]
    assert (january["month"], january["rows_in"], january["rows_out"]) == ("2023-01", 20, 11)
    assert (february["month"], february["rows_in"], february["rows_out"]) == ("2023-02", 10, 7)
    assert february["dropped"]["outlier"] == 3
    assert [rule["name"] for rule in report["rules"]] == list(EXPECTED_DROPPED)


def test_outlier_thresholds_come_from_train_months(spark, checked):
    report = transform.run_transform(spark, checked, checked.months)

    # квантиль по январю; февральская стоимость 999 на порог не повлияла
    assert report["thresholds"] == {
        "quantile": 0.999,
        "computed_on": ["2023-01"],
        "values": {"trip_distance": 10.0, "duration_minutes": 19.0, "total_amount": 22.2},
    }


def test_month_without_train_data_cannot_set_thresholds(config_path):
    cfg = load_config(config_path, "local")
    assert transform.train_months(cfg, [(2023, 1), (2023, 2)]) == [(2023, 1)]
    with pytest.raises(StepError, match="нет ни одного месяца обучения"):
        transform.train_months(cfg, [(2023, 2)])


# --- Результат ---


def test_clean_trips_are_written_with_zone_names(spark, checked):
    transform.run_transform(spark, checked, checked.months)

    written = spark.read.parquet(checked.trips_path)
    assert [(f.name, f.dataType) for f in written.schema.fields] == [
        (f.name, f.dataType) for f in PROCESSED_TRIPS_SCHEMA.fields
    ]
    trips = read_output(spark, checked)
    assert trips.count() == 18
    first = trips.filter("month = 1 and trip_distance = 1.0").first()
    assert first["pickup_zone"] == "Lincoln Square East"
    assert first["dropoff_zone"] == "Upper East Side North"
    assert (first["pickup_borough"], first["pickup_service_zone"]) == ("Manhattan", "Yellow Zone")
    assert first["duration_minutes"] == 10.0
    # строки без пяти полей (payment_type = 0) не отбрасываются, пропуски остаются
    details = trips.filter("payment_type = 0").collect()
    assert len(details) == 2 and {row["passenger_count"] for row in details} == {None}


def test_output_is_partitioned_by_file_month_in_zstd(spark, checked):
    transform.run_transform(spark, checked, checked.months)

    root = Path(checked.trips_path)
    partitions = sorted(path.relative_to(root).as_posix() for path in root.glob("year=*/month=*"))
    assert partitions == ["year=2023/month=1", "year=2023/month=2"]
    files = [path.name for path in root.rglob("part-*")]
    assert files and all(name.endswith(".zstd.parquet") for name in files)
    # копия в snappy нужна только для сравнения и после замера удаляется
    assert not Path(checked.path("processed", "_codec_check")).exists()


def test_codecs_and_cache_are_measured(spark, checked):
    report = transform.run_transform(spark, checked, checked.months)

    zstd, snappy = report["codecs"]
    assert (zstd["codec"], snappy["codec"]) == ("zstd", "snappy")
    assert zstd["bytes"] > 0 and snappy["bytes"] > 0
    cache = report["cache"]
    assert cache["rows"] == 18
    assert cache["memory_bytes"] + cache["disk_bytes"] > 0
    assert min(cache["count_without_cache_s"], cache["count_from_cache_s"]) >= 0
    # после шага в кеше ничего не остаётся
    assert transform.cached_bytes(spark) == (0, 0)


def test_zones_are_joined_by_broadcast(spark, checked):
    zones = transform.read_zones(spark, checked)
    trips = transform.add_duration(ingest.read_trips(spark, checked))

    joined = transform.add_zone_names(trips, zones)

    plan = joined._jdf.queryExecution().sparkPlan().toString()
    assert plan.count("BroadcastHashJoin") == 2
    assert "SortMergeJoin" not in plan


def test_repeated_run_replaces_output(spark, checked):
    transform.run_transform(spark, checked, checked.months)
    transform.run_transform(spark, checked, checked.months)

    assert read_output(spark, checked).count() == 18


def test_report_is_written(spark, checked):
    report = transform.run_transform(spark, checked, checked.months)

    saved = json.loads(Path(checked.report_path("transform")).read_text(encoding="utf-8"))
    assert saved == report
    assert saved["status"] == "ok"
    assert saved["output"] == {"path": checked.trips_path, "partitions": 2}
    assert saved["run"]["months"] == ["2023-01", "2023-02"]


# --- Что нужно до очистки ---


def test_ingest_report_is_required(spark, checked):
    Path(checked.report_path("ingest")).unlink()

    with pytest.raises(StepError, match="нет файла .*ingest.json"):
        transform.run_transform(spark, checked, checked.months)


@pytest.mark.parametrize(
    "text, reason",
    [
        (
            '{"status": "failed", "run": {"months": ["2023-01", "2023-02"]}}',
            "завершился с проблемами",
        ),
        ('{"status": "ok", "run": {"months": ["2023-02"]}}', "не обрабатывал месяцы 2023-01"),
        ("{", "повреждён"),
        ("[]", "повреждён"),
    ],
    ids=["failed", "month_not_checked", "not_json", "not_object"],
)
def test_months_must_pass_ingest_check(spark, checked, text, reason):
    Path(checked.report_path("ingest")).write_text(text, encoding="utf-8")

    with pytest.raises(StepError, match=reason):
        transform.run_transform(spark, checked, checked.months)


def test_zones_parquet_is_required(spark, checked):
    transform.storage.delete(spark, checked.zones_path, recursive=True)

    with pytest.raises(StepError, match="нет справочника зон"):
        transform.run_transform(spark, checked, checked.months)


def test_previous_report_is_removed_when_run_stops(spark, checked):
    transform.run_transform(spark, checked, checked.months)
    Path(checked.report_path("ingest")).unlink()

    with pytest.raises(StepError):
        transform.run_transform(spark, checked, checked.months)
    assert not Path(checked.report_path("transform")).exists()


def test_session_time_zone_must_be_utc(spark, checked):
    spark.conf.set("spark.sql.session.timeZone", "America/New_York")
    try:
        with pytest.raises(ingest.IngestError, match="нужен UTC"):
            transform.run_transform(spark, checked, checked.months)
    finally:
        spark.conf.set("spark.sql.session.timeZone", "UTC")


# --- Запуск скриптом ---


def test_main_prints_summary(spark, checked, config_path, monkeypatch, capsys):
    run_main(monkeypatch, spark, config_path)

    output = capsys.readouterr().out
    assert "Пороги выбросов (квантиль 0.999 по месяцам обучения, 1)" in output
    assert "  outlier" in output and "Отброшено:" in output
    assert "2023-02  было" in output
    assert "Всего: было 30, осталось 18, отброшено 40.00 %" in output
    assert "Запись: zstd" in output and "snappy" in output


def test_main_reports_error_in_one_line(spark, checked, config_path, monkeypatch):
    Path(checked.report_path("ingest")).unlink()

    with pytest.raises(SystemExit) as exit_info:
        run_main(monkeypatch, spark, config_path)

    assert str(exit_info.value.code).startswith("Ошибка: нет файла")
