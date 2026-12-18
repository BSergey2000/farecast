"""Небольшие файлы рядом с данными: манифест загрузки и JSON-отчёты шагов.

Используемые библиотеки: pyspark.

Файлы читаются и пишутся через файловую систему Hadoop — ту же, через которую Spark работает
с данными. Поэтому один и тот же код подходит и для локальной папки, и для бакета Object Storage
(пути s3a://). На кластере Data Processing отдельные ключи для этого не нужны: доступ к бакету
даёт сервисный аккаунт кластера.
"""

from __future__ import annotations

from pathlib import Path

from pyspark.sql import SparkSession


def _locate(spark: SparkSession, path: str):
    """Файловая система Hadoop и объект пути для строки path."""
    hadoop_path = spark.sparkContext._jvm.org.apache.hadoop.fs.Path(path)
    file_system = hadoop_path.getFileSystem(spark.sparkContext._jsc.hadoopConfiguration())
    return file_system, hadoop_path


def exists(spark: SparkSession, path: str) -> bool:
    file_system, hadoop_path = _locate(spark, path)
    return file_system.exists(hadoop_path)


def size(spark: SparkSession, path: str) -> int:
    """Размер файла в байтах; для каталога — суммарный размер файлов в нём."""
    file_system, hadoop_path = _locate(spark, path)
    return file_system.getContentSummary(hadoop_path).getLength()


def delete(spark: SparkSession, path: str, recursive: bool = False) -> None:
    """Удаляет файл, а с recursive=True — и каталог со всем содержимым. Если их нет, ничего
    не делает."""
    file_system, hadoop_path = _locate(spark, path)
    file_system.delete(hadoop_path, recursive)


def upload(spark: SparkSession, local_path: str, path: str) -> None:
    """Копирует файл с диска машины, где работает драйвер, в хранилище (папку или бакет)."""
    file_system, hadoop_path = _locate(spark, path)
    source = spark.sparkContext._jvm.org.apache.hadoop.fs.Path(Path(local_path).resolve().as_uri())
    file_system.copyFromLocalFile(False, True, source, hadoop_path)


def read_text(spark: SparkSession, path: str) -> str:
    file_system, hadoop_path = _locate(spark, path)
    stream = file_system.open(hadoop_path)
    try:
        return spark.sparkContext._jvm.org.apache.commons.io.IOUtils.toString(stream, "UTF-8")
    finally:
        stream.close()


def write_text(spark: SparkSession, path: str, text: str) -> None:
    """Записывает текстовый файл, заменяя существующий."""
    file_system, hadoop_path = _locate(spark, path)
    # На локальном диске Hadoop кладёт рядом с файлом контрольную сумму (.crc) и потом отказывается
    # читать файл, исправленный вручную. Для небольших отчётов она не нужна.
    file_system.setWriteChecksum(False)
    try:
        stream = file_system.create(hadoop_path, True)
        try:
            stream.write(bytearray(text, "utf-8"))
        finally:
            stream.close()
    finally:
        file_system.setWriteChecksum(True)
