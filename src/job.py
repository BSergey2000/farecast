"""Точка входа заданий PySpark на кластере Yandex Data Processing.

Используемые библиотеки: pyspark.

DAG farecast_pipeline запускает каждый шаг как задание PySpark: главный файл — этот модуль,
выложенный в бакет как code/job.py, остальной код проекта приходит архивом code/farecast.zip
(python_file_uris), конфиг лежит рядом в JSON. Выкладывает всё это src/deploy.py.

SparkSession: на кластере сначала берётся сессия, которую создал spark-submit, через неё читается
конфиг из бакета, затем create_spark применяет к той же сессии настройки профиля. Подключение к
Object Storage на кластере даёт сервисный аккаунт, ключи не нужны.

Конфиг читается через Spark, а не из рабочей папки: на лёгком кластере задания идут в режиме client,
драйвер работает на хосте-мастере, и файлы из file_uris до его рабочей папки могут не дойти.

Несколько шагов подряд идут в одной сессии: задача etl в DAG — это ingest и transform.

Запуск:

    # на кластере (так его вызывает DAG)
    job.py --steps ingest transform --config s3a://<бакет>/code/config.json --env cluster

    # локально, для проверки той же точки входа
    python -m src.job --steps ingest transform
"""

from __future__ import annotations

import argparse
import sys
from typing import Callable, Dict, Tuple

from pyspark.sql import SparkSession

from src.common import storage
from src.common.config import Config, add_common_args, config_from_text, load_config
from src.common.spark import create_spark
from src.common.steps import StepError
from src.etl import ingest, transform
from src.features import build_features
from src.train import evaluate, train

# Шаг: функция, которая его выполняет, и функция, которая печатает итог.
Step = Tuple[Callable[..., dict], Callable[[Config, dict], None]]

STEPS: Dict[str, Step] = {
    "ingest": (ingest.run_ingest, ingest.print_summary),
    "transform": (transform.run_transform, transform.print_summary),
    "features": (build_features.run_features, build_features.print_summary),
    "train": (train.run_train, train.print_summary),
    "evaluate": (evaluate.run_evaluate, evaluate.print_summary),
}


class JobError(ValueError):
    """Шаг завершился с ошибкой или нашёл проблемы в данных."""


def is_remote(path: str) -> bool:
    """Путь в бакете или в другой файловой системе Hadoop: s3a://, hdfs://, file://."""
    return "://" in path


def prepare(config_path: str, env: str | None, app_name: str) -> tuple[SparkSession, Config]:
    """Создаёт сессию и читает конфиг: из бакета через Spark или с локального диска."""
    if not is_remote(config_path):
        cfg = load_config(config_path, env)
        return create_spark(cfg, app_name), cfg
    # Сессию с master и памятью драйвера уже создал spark-submit, настройки профиля пока не нужны.
    spark = SparkSession.builder.appName(app_name).getOrCreate()
    cfg = config_from_text(storage.read_text(spark, config_path), config_path, env)
    # Та же сессия: getOrCreate применяет к ней настройки профиля (часовой пояс, кодек Parquet).
    return create_spark(cfg, app_name), cfg


def run_steps(spark: SparkSession, cfg: Config, steps: list[str]) -> None:
    """Выполняет шаги по порядку; каждый проверяет, что предыдущий завершился успешно."""
    months = cfg.months
    for step in steps:
        run, print_summary = STEPS[step]
        print(f"=== {step}: профиль {cfg.env}, месяцев {len(months)}", flush=True)
        try:
            report = run(spark, cfg, months)
        except (StepError, ingest.IngestError) as error:  # понятная причина без трассировки
            raise JobError(f"шаг {step}: {error}") from error
        print_summary(cfg, report)
        if report.get("problems"):
            raise JobError(f"шаг {step} нашёл проблемы в данных, следующие шаги не запускаются")


def main() -> None:
    parser = argparse.ArgumentParser(description="Задание FareCast для Data Processing")
    add_common_args(parser)
    parser.add_argument("--steps", nargs="+", required=True, choices=list(STEPS), help="шаги")
    args = parser.parse_args()

    steps = list(dict.fromkeys(args.steps))
    spark, cfg = prepare(args.config, args.env, "farecast-" + "-".join(steps))
    print(f"Spark {spark.version}; master: {spark.sparkContext.master}; конфиг: {args.config}")
    try:
        run_steps(spark, cfg, steps)
    except JobError as error:
        sys.exit(f"Ошибка: {error}")
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
