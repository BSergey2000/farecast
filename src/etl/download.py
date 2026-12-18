"""Загрузка исходных данных NYC TLC в слой raw.

Используемые библиотеки: requests (скачивание), pyarrow (метаданные Parquet),
boto3 (Yandex Object Storage). Spark на этом шаге не нужен.

Куда складываются файлы, определяет профиль в конфиге:
  - local и local_full — папка data/raw на диске;
  - local_dag          — папка data/dag/raw;
  - cluster            — бакет Object Storage, префикс raw/.

Подключение к Object Storage: boto3, endpoint https://storage.yandexcloud.net. Ключ сервисного
аккаунта берётся из переменных окружения AWS_ACCESS_KEY_ID и AWS_SECRET_ACCESS_KEY (файл .env).

Что делает скрипт:
  1. Скачивает месячные файлы поездок и справочник зон с сайта TLC.
  2. Для каждого файла сохраняет размер, число строк и схему в raw/manifest.json.
  3. Показывает, какие колонки отличаются по имени или типу в разных месяцах.

Файл, который уже лежит на месте и совпадает по размеру с источником, повторно не скачивается.

Запуск:

    python -m src.etl.download                           # месяцы из профиля
    python -m src.etl.download --months 2023-01 2023-02  # только указанные месяцы
    python -m src.etl.download --env cluster             # весь период в бакет
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import boto3
import pyarrow.parquet as pq
import requests
from botocore.config import Config as BotoConfig
from botocore.exceptions import BotoCoreError, ClientError
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from src.common.config import (
    RAW_MANIFEST,
    RAW_TRIPS_DIR,
    RAW_ZONES_DIR,
    Config,
    Month,
    add_common_args,
    add_months_arg,
    format_int,
    format_month,
    load_config,
    selected_months,
)

CHUNK_SIZE = 1024 * 1024
TIMEOUT = (10, 120)  # секунды: соединение, чтение
ZONES_KEY = "zones"


# --- Куда складываем файлы ---


class LocalStorage:
    """Слой raw в папке на диске."""

    def __init__(self, root: str):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def size(self, key: str) -> int | None:
        path = self.root / key
        return path.stat().st_size if path.is_file() else None

    def upload(self, source: Path, key: str) -> None:
        target = self.root / key
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(source), str(target))

    def read_text(self, key: str) -> str | None:
        path = self.root / key
        return path.read_text(encoding="utf-8") if path.is_file() else None

    def write_text(self, key: str, text: str) -> None:
        path = self.root / key
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")

    def staging_dir(self) -> str | None:
        # Временные файлы держим рядом с данными: перенос на место не копирует файл между дисками.
        return str(self.root)


class ObjectStorage:
    """Слой raw в бакете Yandex Object Storage."""

    def __init__(self, client, bucket: str, prefix: str):
        self.client = client
        self.bucket = bucket
        self.prefix = prefix.strip("/")

    def _key(self, key: str) -> str:
        return f"{self.prefix}/{key}"

    def size(self, key: str) -> int | None:
        try:
            return self.client.head_object(Bucket=self.bucket, Key=self._key(key))["ContentLength"]
        except ClientError as error:
            if error.response["Error"]["Code"] in ("404", "NoSuchKey", "NotFound"):
                return None
            raise

    def upload(self, source: Path, key: str) -> None:
        self.client.upload_file(str(source), self.bucket, self._key(key))

    def read_text(self, key: str) -> str | None:
        try:
            body = self.client.get_object(Bucket=self.bucket, Key=self._key(key))["Body"]
        except ClientError as error:
            if error.response["Error"]["Code"] in ("404", "NoSuchKey", "NotFound"):
                return None
            raise
        return body.read().decode("utf-8")

    def write_text(self, key: str, text: str) -> None:
        self.client.put_object(Bucket=self.bucket, Key=self._key(key), Body=text.encode("utf-8"))

    def staging_dir(self) -> str | None:
        return None  # системная временная папка


def s3_client(cfg: Config):
    """Клиент Object Storage. Ключи boto3 берёт из AWS_ACCESS_KEY_ID и AWS_SECRET_ACCESS_KEY."""
    return boto3.client(
        "s3",
        endpoint_url=cfg.endpoint,
        region_name=cfg.region,
        # Контрольные суммы считаем только там, где их требует протокол: с настройками
        # по умолчанию новые версии boto3 добавляют заголовки, рассчитанные на AWS.
        config=BotoConfig(
            request_checksum_calculation="when_required",
            response_checksum_validation="when_required",
            # Соединение иногда рвётся посреди загрузки части файла, поэтому повторов больше,
            # чем по умолчанию (5).
            retries={"mode": "standard", "max_attempts": 10},
        ),
    )


def make_storage(cfg: Config) -> LocalStorage | ObjectStorage:
    """Выбирает хранилище по профилю: локальная папка или бакет."""
    if not cfg.uses_object_storage:
        return LocalStorage(cfg.path("raw"))
    return ObjectStorage(s3_client(cfg), cfg.bucket, cfg.data["layers"]["raw"])


# --- Скачивание ---


def http_session() -> requests.Session:
    """Сессия с повторами при сетевых ошибках и ответах 5xx."""
    retry = Retry(total=3, backoff_factor=2, status_forcelist=(500, 502, 503, 504))
    session = requests.Session()
    session.mount("https://", HTTPAdapter(max_retries=retry))
    # Просим файлы без сжатия при передаче: иначе сервер отдаёт CSV в gzip и не сообщает размер.
    session.headers["Accept-Encoding"] = "identity"
    return session


def remote_size(session: requests.Session, url: str) -> int:
    """Размер файла в источнике по заголовку Content-Length."""
    response = session.head(url, timeout=TIMEOUT, allow_redirects=True)
    response.raise_for_status()
    if "Content-Length" not in response.headers:
        raise IOError("источник не сообщил размер файла")
    return int(response.headers["Content-Length"])


def fetch(session: requests.Session, url: str, target: Path, expected_size: int) -> None:
    """Скачивает файл по частям и проверяет, что он пришёл целиком."""
    with session.get(url, stream=True, timeout=TIMEOUT) as response:
        response.raise_for_status()
        with open(target, "wb") as file:
            for chunk in response.iter_content(CHUNK_SIZE):
                file.write(chunk)
    actual_size = target.stat().st_size
    if actual_size != expected_size:
        raise IOError(f"файл скачан не полностью: {actual_size} из {expected_size} байт")


# --- Описание файлов ---


def parquet_info(path: Path) -> dict:
    """Число строк и схема из метаданных Parquet. Данные файла при этом не читаются."""
    parquet = pq.ParquetFile(path)
    try:
        schema = [{"name": field.name, "type": str(field.type)} for field in parquet.schema_arrow]
        return {"rows": parquet.metadata.num_rows, "columns": len(schema), "schema": schema}
    finally:
        parquet.close()


def csv_info(path: Path) -> dict:
    """Число строк данных и названия колонок CSV-файла."""
    with open(path, encoding="utf-8", newline="") as file:
        reader = csv.reader(file)
        header = next(reader)
        rows = sum(1 for row in reader if row)
    return {"rows": rows, "columns": len(header), "schema": [{"name": name} for name in header]}


def schema_differences(files: list[dict]) -> list[dict]:
    """Колонки, у которых в разных месяцах отличается имя или тип.

    Колонки сопоставляются по имени без учёта регистра: так находится и переименование
    airport_fee в Airport_fee.
    """
    variants: dict[str, dict[tuple[str, str], list[str]]] = {}
    for entry in sorted(files, key=lambda item: item["month"]):
        for column in entry["schema"]:
            key = (column["name"], column["type"])
            variants.setdefault(column["name"].lower(), {}).setdefault(key, []).append(
                entry["month"]
            )

    all_months = {entry["month"] for entry in files}
    differences = []
    for column, by_variant in variants.items():
        present_in = {month for months in by_variant.values() for month in months}
        if len(by_variant) > 1 or present_in != all_months:
            differences.append(
                {
                    "column": column,
                    "variants": [
                        {"name": name, "type": type_, "months": months}
                        for (name, type_), months in by_variant.items()
                    ],
                }
            )
    return differences


# --- Основная логика ---


def sync_file(
    session, storage, staging: Path, url: str, key: str, previous: dict | None, force: bool
):
    """Кладёт один файл в хранилище и возвращает его описание и признак «скачан заново»."""
    size = remote_size(session, url)
    if not force and previous and previous.get("bytes") == size and storage.size(key) == size:
        return previous, False

    local = staging / Path(key).name
    fetch(session, url, local, size)
    info = parquet_info(local) if key.endswith(".parquet") else csv_info(local)
    storage.upload(local, key)
    return {"name": Path(key).name, "url": url, "bytes": size, **info}, True


def run_download(cfg: Config, months: list[Month], force: bool = False) -> tuple[dict, list[str]]:
    """Загружает указанные месяцы и справочник зон, обновляет manifest.json.

    Возвращает манифест и список ошибок. Ошибка на одном файле не останавливает остальные.
    """
    storage = make_storage(cfg)
    session = http_session()

    saved = storage.read_text(RAW_MANIFEST)
    manifest = json.loads(saved) if saved else {}
    files = {entry["month"]: entry for entry in manifest.get("files", [])}
    errors = []

    with tempfile.TemporaryDirectory(prefix=".download_", dir=storage.staging_dir()) as tmp:
        staging = Path(tmp)

        for year, month in months:
            label = format_month((year, month))
            key = f"{RAW_TRIPS_DIR}/{cfg.trips_file_name(year, month)}"
            try:
                entry, downloaded = sync_file(
                    session,
                    storage,
                    staging,
                    cfg.trips_url(year, month),
                    key,
                    files.get(label),
                    force,
                )
            except Exception as error:  # сеть, хранилище или повреждённый файл
                errors.append(f"{label}: {error}")
                print(f"{label}  ОШИБКА: {error}")
                continue
            files[label] = {"month": label, **entry}
            status = "скачан" if downloaded else "уже есть"
            rows, size = format_int(entry["rows"]), format_mb(entry["bytes"])
            print(f"{label}  {rows:>11} строк  {size:>9}  {status}")

        key = f"{RAW_ZONES_DIR}/{cfg.zones_file_name}"
        try:
            zones, downloaded = sync_file(
                session, storage, staging, cfg.zones_url, key, manifest.get(ZONES_KEY), force
            )
            manifest[ZONES_KEY] = zones
            status = "скачан" if downloaded else "уже есть"
            print(f"Справочник зон: {zones['rows']} строк, {zones['columns']} колонки, {status}")
        except Exception as error:
            errors.append(f"справочник зон: {error}")
            print(f"Справочник зон  ОШИБКА: {error}")

    ordered = [files[label] for label in sorted(files)]
    manifest.update(
        {
            "source": cfg.data["source"]["base_url"],
            "updated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "files": ordered,
            "totals": {
                "files": len(ordered),
                "rows": sum(entry["rows"] for entry in ordered),
                "bytes": sum(entry["bytes"] for entry in ordered),
            },
            "schema_differences": schema_differences(ordered),
        }
    )
    storage.write_text(RAW_MANIFEST, json.dumps(manifest, ensure_ascii=False, indent=2))
    return manifest, errors


# --- Вывод ---


def format_mb(size: int) -> str:
    return f"{size / 1e6:.1f} МБ"


def format_months(months: list[str]) -> str:
    """Сворачивает список месяцев: «2022-01…2023-01 (13)»."""
    if len(months) == 1:
        return months[0]
    return f"{months[0]}…{months[-1]} ({len(months)})"


def print_summary(cfg: Config, manifest: dict) -> None:
    totals = manifest["totals"]
    print()
    print(
        f"Всего в {cfg.path('raw')}: файлов {totals['files']}, "
        f"строк {format_int(totals['rows'])}, размер {totals['bytes'] / 1e9:.2f} ГБ"
    )
    differences = manifest["schema_differences"]
    if not differences:
        print("Схема всех файлов одинаковая.")
        return
    print(f"Колонок с отличиями в схеме: {len(differences)}")
    for difference in differences:
        parts = [
            f"{variant['name']} {variant['type']} [{format_months(variant['months'])}]"
            for variant in difference["variants"]
        ]
        print("  " + "  |  ".join(parts))


def main() -> None:
    parser = argparse.ArgumentParser(description="Загрузка данных NYC TLC в слой raw")
    add_common_args(parser)
    add_months_arg(parser)
    parser.add_argument(
        "--force", action="store_true", help="скачать заново, даже если файл уже есть"
    )
    args = parser.parse_args()

    cfg = load_config(args.config, args.env)
    months = selected_months(args, cfg)
    print(f"Профиль: {cfg.env}; месяцев: {len(months)}; куда: {cfg.path('raw')}")

    try:
        manifest, errors = run_download(cfg, months, args.force)
    except (BotoCoreError, ClientError) as error:
        # Нет ключей в .env, нет прав на бакет или бакета не существует
        sys.exit(f"Нет доступа к Object Storage: {error}. Проверьте ключи в .env и имя бакета.")
    print_summary(cfg, manifest)
    if errors:
        print(f"\nНе загружено файлов: {len(errors)}")
        sys.exit(1)


if __name__ == "__main__":
    main()
