"""Проверки шага очистки, которым не нужна сессия Spark."""

from src.common.config import load_config
from src.etl import transform
from tests.test_config import CONFIG_PATH

RULES = ["outside_month", "bad_amount", "outlier"]


def test_counts_are_split_by_month_and_rule():
    rows = [
        {"year": 2023, "month": 2, "drop_reason": None, "count": 90},
        {"year": 2023, "month": 2, "drop_reason": "outlier", "count": 4},
        {"year": 2023, "month": 1, "drop_reason": None, "count": 100},
        {"year": 2023, "month": 1, "drop_reason": "bad_amount", "count": 7},
        {"year": 2023, "month": 1, "drop_reason": "outside_month", "count": 3},
    ]

    months = transform.count_by_month(rows, [(2023, 2), (2023, 1)], RULES)

    assert months == [
        {
            "month": "2023-01",
            "rows_in": 110,
            "rows_out": 100,
            "dropped": {"outside_month": 3, "bad_amount": 7, "outlier": 0},
        },
        {
            "month": "2023-02",
            "rows_in": 94,
            "rows_out": 90,
            "dropped": {"outside_month": 0, "bad_amount": 0, "outlier": 4},
        },
    ]


def test_month_without_rows_is_listed():
    months = transform.count_by_month([], [(2023, 1)], RULES)
    assert months[0]["rows_in"] == months[0]["rows_out"] == 0


def test_share_of_dropped_rows():
    assert transform.share(1, 3) == 33.33
    assert transform.share(0, 0) == 0.0


def test_summary_is_printed(capsys):
    report = {
        "thresholds": {
            "quantile": 0.999,
            "computed_on": ["2023-01"],
            "values": {"trip_distance": 28.7, "duration_minutes": 245.03, "total_amount": 157.14},
        },
        "rules": [
            {"name": "bad_amount", "description": "отрицательная сумма"},
            {"name": "outlier", "description": "выброс"},
        ],
        "dropped": {"bad_amount": 1_234, "outlier": 10},
        "totals": {
            "rows_in": 100_000,
            "rows_out": 98_756,
            "dropped": 1_244,
            "dropped_percent": 1.24,
        },
        "months": [
            {"month": "2023-01", "rows_in": 100_000, "rows_out": 98_756, "dropped": {}},
        ],
        "cache": {
            "storage_level": "MEMORY_AND_DISK",
            "count_without_cache_s": 3.1,
            "count_filling_cache_s": 5.2,
            "count_from_cache_s": 0.4,
            "memory_bytes": 512_300_000,
            "disk_bytes": 0,
        },
        "codecs": [
            {"codec": "zstd", "seconds": 4.1, "bytes": 85_300_000},
            {"codec": "snappy", "seconds": 3.9, "bytes": 110_200_000},
        ],
        "run": {"seconds": 40.2},
        "output": {"path": "data/processed/trips"},
    }

    transform.print_summary(load_config(CONFIG_PATH, "local"), report)

    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == (
        "Пороги выбросов (квантиль 0.999 по месяцам обучения, 1): расстояние 28.70 мили, "
        "длительность 245.0 мин, стоимость 157.14 $"
    )
    assert lines[2] == "  bad_amount           1 234   1.23 %  отрицательная сумма"
    assert lines[4] == "2023-01  было     100 000  осталось      98 756  отброшено 1.24 %"
    assert lines[6] == "Запись: zstd 4.1 с, 85.3 МБ; snappy 3.9 с, 110.2 МБ"
    assert lines[7] == "Всего: было 100 000, осталось 98 756, отброшено 1.24 %; время шага 40.2 с"
    assert lines[-1] == "Отчёт: data/reports/transform.json"
