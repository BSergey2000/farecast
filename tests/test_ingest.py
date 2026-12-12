"""Проверки логики шага ingest, которым не нужна сессия Spark."""

import sys

import pytest
from pyspark.sql.types import DoubleType, StructField, StructType, TimestampType

from src.common.config import load_config
from src.common.spark import error_summary
from src.etl import ingest
from src.etl.schemas import (
    PERIOD_COLUMNS,
    SOURCE_SCHEMAS,
    TRIPS_SCHEMA,
    schema_mapping,
    unified_name,
)
from tests.test_config import CONFIG_PATH


def month_entry(month="2023-01", variant="v1", rows=100, **changes):
    """Запись отчёта о месяце без расхождений."""
    entry = {
        "month": month,
        "variant": variant,
        "rows": rows,
        "manifest_rows": rows,
        "pickup_min": "2023-01-01 00:00:00",
        "pickup_max": "2023-01-31 23:59:59",
        "before_month": 0,
        "after_month": 0,
        "rows_with_nulls": 0,
        "nulls": {field.name: 0 for field in ingest.TRIP_FIELDS},
        "cast_changes": {name: 0 for name in ingest.INT_COLUMNS},
        "time_with_zone": [],
    }
    entry.update(changes)
    return entry


ZONES = {"rows": 265, "distinct_ids": 265, "empty_ids": 0, "empty_names": 0}


def test_each_variant_maps_to_unified_schema():
    unified = [field.name for field in TRIPS_SCHEMA.fields if field.name not in PERIOD_COLUMNS]
    assert len(unified) == 19
    for schema in SOURCE_SCHEMAS.values():
        assert [unified_name(field.name) for field in schema.fields] == unified


def test_detect_variant():
    assert ingest.detect_variant(SOURCE_SCHEMAS["v1"]) == "v1"
    assert ingest.detect_variant(SOURCE_SCHEMAS["v2"]) == "v2"


def test_detect_variant_ignores_column_order_and_nullable():
    fields = [StructField(f.name, f.dataType, False) for f in SOURCE_SCHEMAS["v2"].fields]
    assert ingest.detect_variant(StructType(fields[::-1])) == "v2"


def test_detect_variant_accepts_time_without_zone():
    class TimeWithoutZone(TimestampType):
        """Так Spark 3.4 и новее называет время из файлов TLC, если схема не задана."""

        def simpleString(self):
            return "timestamp_ntz"

    fields = [
        StructField(
            f.name, TimeWithoutZone() if isinstance(f.dataType, TimestampType) else f.dataType
        )
        for f in SOURCE_SCHEMAS["v1"].fields
    ]
    assert ingest.detect_variant(StructType(fields)) == "v1"


def test_detect_variant_rejects_unknown_schema():
    fields = list(SOURCE_SCHEMAS["v2"].fields)

    # лишняя колонка: такая есть в файлах 2025 года
    extra = StructType(fields + [StructField("cbd_congestion_fee", DoubleType())])
    with pytest.raises(ingest.IngestError, match="лишняя колонка cbd_congestion_fee"):
        ingest.detect_variant(extra)

    with pytest.raises(ingest.IngestError, match="нет колонки Airport_fee"):
        ingest.detect_variant(StructType(fields[:-1]))

    changed = [StructField("VendorID", DoubleType())] + fields[1:]
    with pytest.raises(ingest.IngestError, match="VendorID имеет тип double вместо int"):
        ingest.detect_variant(StructType(changed))


def test_schema_mapping_lists_columns_that_differ():
    mapping = {row["column"]: row for row in schema_mapping()}
    assert mapping["vendor_id"] == {
        "column": "vendor_id",
        "type": "int",
        "v1": "VendorID bigint",
        "v2": "VendorID int",
    }
    assert mapping["airport_fee"]["v1"] == "airport_fee double"
    assert mapping["airport_fee"]["v2"] == "Airport_fee double"
    # колонки, которые везде называются и хранятся одинаково, в таблицу не попадают
    assert "total_amount" not in mapping
    assert len(mapping) == 9


def test_months_must_be_given_once():
    ingest.check_months([(2023, 1), (2023, 2)])

    with pytest.raises(ingest.IngestError, match="не задан ни один месяц"):
        ingest.check_months([])
    with pytest.raises(ingest.IngestError, match="больше одного раза: 2023-01"):
        ingest.check_months([(2023, 1), (2023, 2), (2023, 1)])


def test_no_problems_when_everything_matches():
    assert ingest.find_problems([month_entry()]) == []


def test_row_count_is_compared_with_manifest():
    problems = ingest.find_problems([month_entry(rows=100, manifest_rows=101)])
    assert problems == ["2023-01: прочитано 100 строк, в manifest.json 101"]

    # строк может оказаться и больше: файл заменили после загрузки
    problems = ingest.find_problems([month_entry(rows=101, manifest_rows=100)])
    assert problems == ["2023-01: прочитано 101 строк, в manifest.json 100"]

    problems = ingest.find_problems([month_entry(manifest_rows=None)])
    assert len(problems) == 1 and "нет в manifest.json" in problems[0]


def test_file_without_rows_is_a_problem():
    assert ingest.find_problems([month_entry(rows=0)]) == ["2023-01: в файле нет строк"]


def test_column_without_values_is_not_a_problem():
    # пропуски — свойство данных, ими занимается шаг очистки
    entry = month_entry()
    entry["nulls"]["airport_fee"] = entry["rows"]
    assert ingest.find_problems([entry]) == []


def test_values_changed_by_cast_are_a_problem():
    entry = month_entry()
    entry["cast_changes"]["passenger_count"] = 3
    problems = ingest.find_problems([entry])
    assert problems == ["2023-01: значения не приводятся к int без потерь: passenger_count (3)"]


def test_time_with_zone_is_found_in_manifest():
    schema = [
        {"name": "VendorID", "type": "int64"},
        {"name": "tpep_pickup_datetime", "type": "timestamp[us, tz=America/New_York]"},
        {"name": "tpep_dropoff_datetime", "type": "timestamp[us]"},
    ]
    zoned = ingest.zoned_time_columns(schema)
    assert zoned == ["tpep_pickup_datetime timestamp[us, tz=America/New_York]"]
    assert ingest.zoned_time_columns(schema[::2]) == []

    problems = ingest.find_problems([month_entry(time_with_zone=zoned)])
    assert len(problems) == 1 and "с часовым поясом" in problems[0]


def test_zones_are_checked_before_writing():
    assert ingest.zones_problems(ZONES, 265) == []

    assert ingest.zones_problems(ZONES, 264) == ["прочитано 265 строк, в manifest.json 264"]
    assert ingest.zones_problems(ZONES, None) == [
        "справочника нет в manifest.json, сверить число строк не с чем"
    ]
    assert ingest.zones_problems(dict(ZONES, distinct_ids=264), 265) == [
        "идентификаторы зон повторяются"
    ]
    assert ingest.zones_problems(dict(ZONES, distinct_ids=264, empty_ids=1), 265) == [
        "строк без идентификатора зоны: 1"
    ]
    assert ingest.zones_problems(dict(ZONES, empty_names=2), 265) == [
        "строк с пропуском в названии: 2"
    ]
    empty = {"rows": 0, "distinct_ids": 0, "empty_ids": 0, "empty_names": 0}
    assert ingest.zones_problems(empty, 0) == ["в файле нет строк"]


def test_summary_of_failed_run_is_printed(capsys):
    report = {
        "months": [month_entry("2023-01"), month_entry("2023-02", "v2", rows=0)],
        "zones": None,
        "totals": {"files": 2, "rows": 100},
        "run": {"seconds": 0.5},
        "problems": ["2023-02: в файле нет строк", "справочник зон не записан: в файле нет строк"],
    }

    ingest.print_summary(load_config(CONFIG_PATH, "local"), report)

    output = capsys.readouterr().out
    lines = output.splitlines()
    assert lines[0].endswith("посадка 2023-01-01 00:00:00 … 2023-01-31 23:59:59")
    # у файла без строк показывать нечего, а справочник зон не записан
    assert lines[1] == "2023-02  v2  " + "0".rjust(11) + " строк"
    assert "Справочник зон" not in output
    assert lines[-3:] == ["Проблем: 2", "  " + report["problems"][0], "  " + report["problems"][1]]


class JavaError:
    """Исключение Java, каким его видит py4j: сообщение, текст и вложенная причина."""

    def __init__(self, name, message=None, cause=None):
        self.name, self.message, self.cause = name, message, cause

    def getMessage(self):
        return self.message

    def getCause(self):
        return self.cause

    def toString(self):
        return f"{self.name}: {self.message}" if self.message else self.name


def spark_error(java_error):
    error = RuntimeError("An error occurred while calling o42.parquet")
    error.java_exception = java_error
    return error


def test_error_summary_is_one_short_line():
    assert error_summary(ValueError("первая строка\n  вторая строка")) == (
        "первая строка вторая строка"
    )
    assert len(error_summary(ValueError("x" * 1000))) == 300
    assert error_summary(ValueError()) == "ValueError"


def test_error_summary_shows_the_deepest_cause_with_a_message():
    footer = JavaError("java.lang.RuntimeException", "trips.parquet\n is not a Parquet file")
    chain = JavaError(
        "org.apache.spark.SparkException",
        "Job aborted due to stage failure",
        JavaError("java.io.IOException", "Could not read footer", footer),
    )
    assert error_summary(spark_error(chain)) == (
        "java.lang.RuntimeException: trips.parquet is not a Parquet file"
    )

    # у самой глубокой причины сообщения нет: берётся ближайшая, у которой оно есть
    silent = JavaError("org.apache.spark.SparkException", "Parquet column cannot be converted")
    silent.cause = JavaError("SchemaColumnConvertNotSupportedException")
    assert error_summary(spark_error(silent)) == (
        "org.apache.spark.SparkException: Parquet column cannot be converted"
    )
    assert error_summary(spark_error(JavaError("java.lang.RuntimeException"))) == (
        "java.lang.RuntimeException"
    )


def test_error_summary_survives_a_looped_chain_of_causes():
    first = JavaError("java.lang.RuntimeException", "первая")
    second = JavaError("java.lang.IllegalStateException", "вторая", first)
    first.cause = second
    assert "java.lang" in error_summary(spark_error(first))


def test_storage_failure_is_reported_in_one_line(monkeypatch):
    def denied(spark, path):
        raise RuntimeError("AccessDenied:\n  нет прав на бакет")

    cfg = load_config(CONFIG_PATH, "local")

    # до манифеста дело не доходит: прежний отчёт удаляется первым
    monkeypatch.setattr(ingest.storage, "delete", denied)
    with pytest.raises(ingest.IngestError) as error_info:
        ingest.run_ingest(None, cfg, cfg.months)
    assert str(error_info.value) == (
        f"нет доступа к {cfg.report_path('ingest')}: AccessDenied: нет прав на бакет"
    )

    monkeypatch.setattr(ingest.storage, "exists", denied)
    with pytest.raises(ingest.IngestError) as error_info:
        ingest.load_manifest(None, cfg)
    assert str(error_info.value) == (
        f"нет доступа к {cfg.raw_manifest_path}: AccessDenied: нет прав на бакет"
    )


def test_bad_month_argument_is_reported_in_one_line(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["ingest", "--months", "2023-13"])

    with pytest.raises(SystemExit) as exit_info:
        ingest.main()

    assert exit_info.value.code == 2
    # текст ошибки наш, а не общий «invalid value» от argparse
    assert "Номер месяца вне диапазона 1–12: '2023-13'" in capsys.readouterr().err
