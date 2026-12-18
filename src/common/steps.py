"""Общее для шагов пайплайна после чтения: отчёты шагов и проверка предыдущего шага.

Используемые библиотеки: pyspark (отчёты читаются и пишутся через src/common/storage.py).

Каждый шаг пишет отчёт reports/<шаг>.json со статусом «ok» и цифрами запуска. Прежний отчёт
удаляется в самом начале запуска, а новый пишется только в конце, после успешной работы.
Следующий шаг начинается с проверки этого отчёта: если предыдущий шаг не завершился или
обрабатывал другие месяцы, он не запустится на неполных данных.
"""

from __future__ import annotations

import json
import platform
import time
from datetime import datetime, timezone

from pyspark.sql import SparkSession

from src.common import storage
from src.common.config import Config, Month, format_month
from src.common.spark import error_summary

COMMANDS = {
    "ingest": "python -m src.etl.ingest",
    "transform": "python -m src.etl.transform",
    "features": "python -m src.features.build_features",
    "train": "python -m src.train.train",
    "evaluate": "python -m src.train.evaluate",
}


class StepError(ValueError):
    """Шаг не может выполниться: нет входных данных, предыдущий шаг не завершён и т. п."""


def reset_report(spark: SparkSession, cfg: Config, step: str) -> None:
    """Удаляет прежний отчёт шага: если запуск оборвётся, старого «ok» не останется."""
    path = cfg.report_path(step)
    try:
        storage.delete(spark, path)
    except Exception as error:  # нет ключей, нет прав на бакет или нет самого бакета
        raise StepError(f"нет доступа к {path}: {error_summary(error)}") from None


def read_json(spark: SparkSession, path: str, hint: str) -> dict:
    """JSON-объект из файла рядом с данными. Любая неудача — StepError с понятной причиной."""
    try:
        text = storage.read_text(spark, path) if storage.exists(spark, path) else None
    except Exception as error:  # нет ключей, нет прав на бакет или нет самого бакета
        raise StepError(f"нет доступа к {path}: {error_summary(error)}") from None
    if text is None:
        raise StepError(f"нет файла {path}; {hint}")
    try:
        data = json.loads(text)
    except ValueError:
        data = None
    if not isinstance(data, dict):
        raise StepError(f"файл {path} повреждён; {hint}")
    return data


def require_step(spark: SparkSession, cfg: Config, step: str, months: list[Month]) -> dict:
    """Отчёт предыдущего шага: он должен быть со статусом «ok» и охватывать все месяцы."""
    hint = f"сначала запустите {COMMANDS[step]}"
    report = read_json(spark, cfg.report_path(step), hint)
    if report.get("status") != "ok":
        raise StepError(f"шаг {step} завершился с проблемами; {hint}")
    done = set((report.get("run") or {}).get("months") or [])
    missing = [format_month(month) for month in months if format_month(month) not in done]
    if missing:
        raise StepError(f"шаг {step} не обрабатывал месяцы {', '.join(missing)}; {hint}")
    return report


def run_info(spark: SparkSession, cfg: Config, months: list[Month], started: float) -> dict:
    """Что и где запускалось: для раздела run в отчёте шага."""
    return {
        "env": cfg.env,
        "months": [format_month(month) for month in months],
        "spark": spark.version,
        "python": platform.python_version(),
        "seconds": round(time.time() - started, 1),
    }


def save_report(spark: SparkSession, cfg: Config, step: str, report: dict) -> dict:
    """Пишет отчёт шага со статусом «ok» и временем записи. Возвращает записанное."""
    report = {
        "status": "ok",
        "updated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        **report,
    }
    storage.write_text(
        spark, cfg.report_path(step), json.dumps(report, ensure_ascii=False, indent=2)
    )
    return report


def timed(action) -> tuple[object, float]:
    """Результат действия и время его выполнения в секундах."""
    started = time.time()
    result = action()
    return result, round(time.time() - started, 1)
