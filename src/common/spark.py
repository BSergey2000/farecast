"""Создание SparkSession для локального запуска и для кластера Yandex Data Processing.

Используемые библиотеки: pyspark.

Подключение к Yandex Object Storage идёт через коннектор s3a:
  - endpoint: storage.yandexcloud.net;
  - на кластере Data Processing права даёт сервисный аккаунт кластера, ключи в коде не нужны;
  - локально ключи берутся из переменных окружения AWS_ACCESS_KEY_ID и AWS_SECRET_ACCESS_KEY
    (файл .env, в git не попадает) и в настройки Spark не копируются.

Проверка окружения:

    python -m src.common.spark --config configs/config.yaml
"""

from __future__ import annotations

import argparse
import shutil
import tempfile

from pyspark.sql import SparkSession

from src.common.config import Config, add_common_args, load_config

# Коннектор s3a для локального запуска. Версия совпадает с версией Hadoop, с которой собран
# PySpark 3.5. На кластере Data Processing коннектор уже установлен.
HADOOP_AWS_PACKAGE = "org.apache.hadoop:hadoop-aws:3.3.4"


def create_spark(cfg: Config, app_name: str) -> SparkSession:
    """Создаёт SparkSession с настройками текущего профиля."""
    settings = cfg.spark
    master = settings.get("master")

    builder = (
        SparkSession.builder.appName(app_name)
        # Время в данных TLC — местное время Нью-Йорка без часового пояса. Фиксируем пояс сессии,
        # чтобы час и день недели считались одинаково локально и на кластере.
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.sql.parquet.compression.codec", cfg.compression)
        # При перезаписи партиционированного датасета заменяются только затронутые партиции.
        .config("spark.sql.sources.partitionOverwriteMode", "dynamic")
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

    if cfg.uses_object_storage:
        builder = (
            builder.config("spark.hadoop.fs.s3a.endpoint", cfg.endpoint)
            .config("spark.hadoop.fs.s3a.endpoint.region", cfg.region)
            .config("spark.hadoop.fs.s3a.path.style.access", "true")
        )
        if master and master.startswith("local"):
            builder = builder.config("spark.jars.packages", HADOOP_AWS_PACKAGE).config(
                "spark.hadoop.fs.s3a.aws.credentials.provider",
                "com.amazonaws.auth.EnvironmentVariableCredentialsProvider",
            )

    spark = builder.getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    return spark


def main() -> None:
    """Проверка окружения: создаёт сессию и локально проверяет запись и чтение Parquet."""
    parser = argparse.ArgumentParser(description="Проверка окружения Spark")
    add_common_args(parser)
    args = parser.parse_args()

    cfg = load_config(args.config, args.env)
    spark = create_spark(cfg, "farecast-smoke")
    print(f"Профиль: {cfg.env}; Spark {spark.version}; master: {spark.sparkContext.master}")
    print(f"Корень данных: {cfg.root}; месяцев в профиле: {len(cfg.months)}")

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

    spark.stop()


if __name__ == "__main__":
    main()
