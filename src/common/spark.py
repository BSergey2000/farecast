"""Создание SparkSession для локального запуска и для кластера Yandex Data Processing.

Используемые библиотеки: pyspark.

Подключение к Yandex Object Storage идёт через коннектор s3a (endpoint storage.yandexcloud.net):
  - на кластере Data Processing коннектор уже настроен, права даёт сервисный аккаунт кластера,
    поэтому ни ключей, ни настроек s3a в коде для кластера нет;
  - при локальном запуске с данными в бакете настройки s3a задаются здесь, а ключи берутся из
    переменных окружения AWS_ACCESS_KEY_ID и AWS_SECRET_ACCESS_KEY (файл .env, в git не попадает).

Проверка окружения:

    python -m src.common.spark --config configs/config.yaml
"""

from __future__ import annotations

import argparse
import platform
import shutil
import tempfile

from pyspark.sql import SparkSession

from src.common import storage
from src.common.config import Config, add_common_args, load_config

# Коннектор s3a для локального запуска. Версия совпадает с версией Hadoop, с которой собран
# PySpark 3.3.2. На кластере Data Processing коннектор уже установлен.
HADOOP_AWS_PACKAGE = "org.apache.hadoop:hadoop-aws:3.3.2"


def create_spark(cfg: Config, app_name: str) -> SparkSession:
    """Создаёт SparkSession с настройками текущего профиля."""
    settings = cfg.spark
    master = settings.get("master")
    is_local = bool(master) and master.startswith("local")

    builder = (
        SparkSession.builder.appName(app_name)
        # Время в данных TLC — местное время Нью-Йорка без часового пояса. Фиксируем пояс сессии,
        # чтобы час и день недели считались одинаково локально и на кластере.
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.sql.parquet.compression.codec", cfg.compression)
        # Время пишем обычным 64-битным типом Parquet. По умолчанию Spark берёт устаревший INT96:
        # он занимает больше места и хранится без статистики по колонке.
        .config("spark.sql.parquet.outputTimestampType", "TIMESTAMP_MICROS")
        # Исходные файлы записаны не Spark, календарь в них обычный: пересчёт старых дат не нужен.
        # Без этой настройки чтение падает, если в файле встретится дата раньше 1900 года.
        .config("spark.sql.parquet.datetimeRebaseModeInRead", "CORRECTED")
        .config("spark.sql.parquet.datetimeRebaseModeInWrite", "CORRECTED")
    )
    if "shuffle_partitions" in settings:
        builder = builder.config(
            "spark.sql.shuffle.partitions", str(settings["shuffle_partitions"])
        )

    # master и память драйвера задаются только локально: на кластере их определяет YARN.
    if master:
        builder = builder.master(master)
    if "driver_memory" in settings:
        builder = builder.config("spark.driver.memory", settings["driver_memory"])

    if cfg.uses_object_storage and is_local:
        builder = (
            builder.config("spark.jars.packages", HADOOP_AWS_PACKAGE)
            .config("spark.hadoop.fs.s3a.endpoint", cfg.endpoint)
            .config("spark.hadoop.fs.s3a.endpoint.region", cfg.region)
            .config("spark.hadoop.fs.s3a.path.style.access", "true")
            .config(
                "spark.hadoop.fs.s3a.aws.credentials.provider",
                "com.amazonaws.auth.EnvironmentVariableCredentialsProvider",
            )
        )

    spark = builder.getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    return spark


def error_summary(error: Exception) -> str:
    """Причина ошибки Spark одной строкой, без трассировки Java на сотню строк."""
    java_error = getattr(error, "java_exception", None)
    text = str(error) if java_error is None else java_error.toString()
    # Причина лежит в глубине цепочки вложенных исключений Java: берём самое глубокое из тех,
    # у которых есть сообщение. Глубина ограничена на случай цепочки, замкнутой в кольцо.
    for _ in range(20):
        if java_error is None:
            break
        if java_error.getMessage():
            text = java_error.toString()
        java_error = java_error.getCause()
    return " ".join(text.split())[:300] or type(error).__name__


def main() -> None:
    """Проверка окружения: версии, запись и чтение Parquet, доступ к бакету."""
    parser = argparse.ArgumentParser(description="Проверка окружения Spark")
    add_common_args(parser)
    args = parser.parse_args()

    cfg = load_config(args.config, args.env)
    spark = create_spark(cfg, "farecast-smoke")
    try:
        print(
            f"Профиль: {cfg.env}; Spark {spark.version}; Python {platform.python_version()}; "
            f"master: {spark.sparkContext.master}"
        )
        print(
            f"Корень данных: {cfg.root}; месяцев в профиле: {len(cfg.months)}; "
            f"часовой пояс сессии: {spark.conf.get('spark.sql.session.timeZone')}"
        )

        if spark.sparkContext.master.startswith("local"):
            target = tempfile.mkdtemp(prefix="farecast_smoke_")
            try:
                frame = spark.createDataFrame([(1, "a"), (2, "b"), (3, "c")], ["id", "value"])
                frame.write.mode("overwrite").parquet(target)
                rows = spark.read.parquet(target).count()
            finally:
                shutil.rmtree(target, ignore_errors=True)
            if rows != 3:
                raise SystemExit(f"Проверка не пройдена: записано 3 строки, прочитано {rows}")
            print(f"Запись и чтение Parquet ({cfg.compression}): OK")

        if cfg.uses_object_storage:
            # Проверка выше пишет во временную папку, поэтому к бакету обращаемся отдельно.
            raw = cfg.path("raw")
            try:
                found = storage.exists(spark, raw)
            except Exception as error:
                raise SystemExit(f"Нет доступа к {raw}: {error_summary(error)}")
            print(f"Доступ к {raw}: OK" + ("" if found else " (данных там пока нет)"))
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
