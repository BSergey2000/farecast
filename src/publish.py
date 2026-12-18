"""Выгрузка локальных результатов в бакет Object Storage.

Используемые библиотеки: boto3 (Yandex Object Storage). Spark на этом шаге не нужен.

Нужна, когда пайплайн считается на своей машине, а результаты должны лежать в бакете. Слои
из папки профиля (data/ у local и local_full, data/dag у local_dag) копируются с той же
раскладкой, что у профиля cluster: raw/, processed/, features/, models/, reports/. Ноутбук
notebooks/eda.ipynb в DataSphere читает отсюда processed/trips и отчёты шагов в reports/.

Подключение к Object Storage: boto3, endpoint https://storage.yandexcloud.net. Ключ сервисного
аккаунта берётся из переменных окружения AWS_ACCESS_KEY_ID и AWS_SECRET_ACCESS_KEY (файл .env),
имя бакета — из storage.bucket в configs/config.yaml.

Файлы сравниваются по содержимому: ETag объекта в бакете сверяется с MD5 локального файла
(у больших файлов, которые грузятся частями, — с MD5 от MD5 частей). Размера мало: после
переобучения метаданные модели того же размера указывают на другие папки этапов. Совпавшие
файлы не загружаются, так что прерванную выгрузку достаточно запустить ещё раз.

Файлы в бакете, которых нет в локальной папке (например, части Parquet от прежнего прогона),
скрипт показывает; с ключом --delete-extra удаляет, иначе ноутбук прочитал бы старые и новые
части вместе. Служебные файлы и папки Spark и загрузки (имена с точки или подчёркивания:
_SUCCESS, .crc, _temporary, .download_*) не выгружаются.

Запуск:

    python -m src.publish --dry-run                  # что будет загружено
    python -m src.publish                            # все слои папки профиля
    python -m src.publish --layers models reports    # только указанные слои
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from boto3.exceptions import Boto3Error
from boto3.s3.transfer import TransferConfig
from botocore.exceptions import BotoCoreError, ClientError

from src.common.config import LAYERS, Config, add_common_args, load_config
from src.etl.download import s3_client

# Файлов загружается одновременно, и у каждого большого файла — частей одновременно. С 8 и 10
# (по умолчанию в boto3) выходило до 80 соединений, и соединения обрывались посреди загрузки.
WORKERS = 4
PART_WORKERS = 4
# Порог и размер части заданы явно: по ним же считается ETag больших файлов.
PART_SIZE = 8 * 1024**2
TRANSFER = TransferConfig(
    multipart_threshold=PART_SIZE, multipart_chunksize=PART_SIZE, max_concurrency=PART_WORKERS
)
READ_BLOCK = 1024**2

STORAGE_ERRORS = (BotoCoreError, ClientError, Boto3Error)
CONTENT_TYPES = {
    ".png": "image/png",
    ".json": "application/json",
    ".csv": "text/csv",
    ".parquet": "application/vnd.apache.parquet",
}


class PublishError(Exception):
    """Выгрузку нельзя начать или закончить: нет папки слоя, бакета, сбой загрузки."""


def is_service(relative: Path) -> bool:
    """Служебный файл: он сам или одна из его папок начинается с точки или подчёркивания."""
    return any(part.startswith((".", "_")) for part in relative.parts)


def local_files(cfg: Config, layers: list[str]) -> dict[str, Path]:
    """Файлы слоёв по ключам в бакете: data/models/metrics.json -> models/metrics.json."""
    root = Path(cfg.root)
    files = {}
    for layer in layers:
        folder = Path(cfg.path(layer))
        if not folder.is_dir():
            raise PublishError(f"нет папки {folder}: сначала нужно выполнить шаг, который её пишет")
        for path in sorted(folder.rglob("*")):
            if path.is_file() and not is_service(path.relative_to(folder)):
                files[path.relative_to(root).as_posix()] = path
    return files


def local_etag(path: Path) -> str:
    """ETag, который получит файл после загрузки с настройками TRANSFER.

    Файл меньше порога загружается одним запросом, его ETag — MD5 содержимого. Больший файл
    грузится частями по PART_SIZE, и ETag — MD5 от склеенных MD5 частей с числом частей
    через дефис.
    """
    if path.stat().st_size < PART_SIZE:
        digest = hashlib.md5()
        with open(path, "rb") as file:
            for block in iter(lambda: file.read(READ_BLOCK), b""):
                digest.update(block)
        return digest.hexdigest()
    parts = []
    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(PART_SIZE), b""):
            parts.append(hashlib.md5(chunk).digest())
    return f"{hashlib.md5(b''.join(parts)).hexdigest()}-{len(parts)}"


def remote_etags(client, bucket: str, prefixes: list[str]) -> dict[str, str]:
    """ETag объектов в бакете под указанными префиксами, без кавычек."""
    etags = {}
    paginator = client.get_paginator("list_objects_v2")
    for prefix in prefixes:
        for page in paginator.paginate(Bucket=bucket, Prefix=prefix + "/"):
            for item in page.get("Contents", []):
                etags[item["Key"]] = item["ETag"].strip('"')
    return etags


def megabytes(size: int) -> str:
    return f"{size / 1024**2:,.1f} МБ".replace(",", " ")


def publish(
    cfg: Config, client, layers: list[str], dry_run: bool, delete_extra: bool = False
) -> dict:
    """Загружает недостающие и изменившиеся файлы; возвращает сводку."""
    if not cfg.bucket:
        raise PublishError("не задано имя бакета: впишите его в storage.bucket")
    files = local_files(cfg, layers)
    prefixes = [cfg.data["layers"][layer] for layer in layers]
    remote = remote_etags(client, cfg.bucket, prefixes)

    print(f"Бакет {cfg.bucket}, папка {cfg.root}, слои: {', '.join(layers)}")
    todo = {key: path for key, path in files.items() if remote.get(key) != local_etag(path)}
    extra = sorted(set(remote) - set(files))
    summary = {
        "files": len(files),
        "uploaded": len(todo),
        "unchanged": len(files) - len(todo),
        "bytes": sum(path.stat().st_size for path in todo.values()),
        "extra": extra,
        "deleted": 0,
    }

    action = "будет загружено" if dry_run else "загружается"
    print(
        f"Файлов {len(files)}: {action} {len(todo)} ({megabytes(summary['bytes'])}), "
        f"уже в бакете {summary['unchanged']}"
    )
    if not dry_run and todo:
        upload_all(client, cfg.bucket, todo)

    if extra:
        print(f"В бакете {len(extra)} файлов, которых нет локально, например {extra[0]}")
        if delete_extra and not dry_run:
            delete_all(client, cfg.bucket, extra)
            summary["deleted"] = len(extra)
            print(f"  удалено: {len(extra)}")
        elif not delete_extra:
            print("  чтобы удалить их, запустите с --delete-extra")
    return summary


def run_all(client_call, items: list, describe) -> None:
    """Выполняет client_call(item) в несколько потоков.

    После первой ошибки задачи, которые ещё не начались, отменяются, а ошибка сообщает,
    на каком файле остановились.
    """
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        futures = {pool.submit(client_call, item): item for item in items}
        for done, future in enumerate(as_completed(futures), start=1):
            item = futures[future]
            try:
                future.result()
            except STORAGE_ERRORS as error:
                for pending in futures:
                    pending.cancel()
                raise PublishError(f"{describe(item)}: {error}") from error
            print(f"  [{done}/{len(items)}] {item}")


def content_type(key: str) -> str:
    """Тип файла для браузера: без него графики по ссылке скачиваются, а не открываются.

    Список задан явно: модуль mimetypes на Windows берёт типы из реестра, и, например, для .csv
    там бывает application/vnd.ms-excel.
    """
    return CONTENT_TYPES.get(Path(key).suffix.lower(), "application/octet-stream")


def upload_all(client, bucket: str, todo: dict[str, Path]) -> None:
    """Загружает файлы и печатает ход выгрузки."""
    run_all(
        lambda key: client.upload_file(
            str(todo[key]),
            bucket,
            key,
            ExtraArgs={"ContentType": content_type(key)},
            Config=TRANSFER,
        ),
        sorted(todo),
        lambda key: f"не удалось загрузить {key}",
    )


def delete_all(client, bucket: str, keys: list[str]) -> None:
    """Удаляет объекты по одному.

    Пакетный delete_objects требует заголовок Content-MD5, а новые версии boto3 вместо него
    отправляют другую контрольную сумму; удаление по одному ключу от этого не зависит.
    """
    run_all(
        lambda key: client.delete_object(Bucket=bucket, Key=key),
        keys,
        lambda key: f"не удалось удалить {key}",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Выгрузка локальных слоёв FareCast в бакет")
    add_common_args(parser)
    parser.add_argument(
        "--layers", nargs="+", choices=LAYERS, default=list(LAYERS), help="какие слои выгрузить"
    )
    parser.add_argument("--dry-run", action="store_true", help="только показать, что изменится")
    parser.add_argument(
        "--delete-extra", action="store_true", help="удалить из бакета файлы, которых нет локально"
    )
    args = parser.parse_args()

    try:
        cfg = load_config(args.config, args.env)
        if cfg.uses_object_storage:
            raise PublishError(f"профиль {cfg.env} и так пишет в бакет, выгружать нечего")
        publish(cfg, s3_client(cfg), args.layers, args.dry_run, args.delete_extra)
    except (ValueError, PublishError) as error:
        sys.exit(f"Ошибка: {error}")
    except STORAGE_ERRORS as error:
        sys.exit(f"Ошибка Object Storage: {error}")


if __name__ == "__main__":
    main()
