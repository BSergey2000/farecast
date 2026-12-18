"""Выкладка кода и конфига в бакет для заданий Yandex Data Processing.

Используемые библиотеки: boto3 (Object Storage), pyyaml (чтение конфига). Spark здесь не нужен.

Подключение к Object Storage: boto3, endpoint https://storage.yandexcloud.net, ключ сервисного
аккаунта из переменных окружения AWS_ACCESS_KEY_ID и AWS_SECRET_ACCESS_KEY (файл .env).

Что кладётся в s3://<бакет>/code/:
  - job.py        — главный файл заданий (копия src/job.py);
  - farecast.zip  — пакет src целиком, задания получают его через python_file_uris;
  - config.json   — configs/config.yaml в JSON: PyYAML в списке пакетов образа 2.1 не указан,
                    а JSON читается стандартной библиотекой.

С ключом --dags-bucket файл DAG копируется ещё и в бакет Managed Airflow, в папку dags/.

Запуск:

    python -m src.deploy --dry-run                    # собрать архив и показать, что выкладывается
    python -m src.deploy                              # код и конфиг в бакет проекта
    python -m src.deploy --dags-bucket <бакет>        # и DAG в бакет Airflow
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import zipfile
from pathlib import Path

from botocore.exceptions import BotoCoreError, ClientError

from src.common.config import Config, add_common_args, load_config
from src.etl.download import s3_client

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PACKAGE = "src"
CODE_PREFIX = "code"
JOB_FILE = "job.py"
ARCHIVE_FILE = "farecast.zip"
CONFIG_FILE = "config.json"
DAG_FILE = PROJECT_ROOT / "dags" / "farecast_pipeline.py"
DAGS_PREFIX = "dags"


def build_archive(target: Path, root: Path = PROJECT_ROOT) -> list[str]:
    """Собирает архив с пакетом src: только исходники .py, без кеша интерпретатора."""
    sources = sorted(
        path for path in (root / PACKAGE).rglob("*.py") if "__pycache__" not in path.parts
    )
    names = [path.relative_to(root).as_posix() for path in sources]
    with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path, name in zip(sources, names):
            archive.write(path, name)
    return names


def cluster_config(cfg: Config) -> str:
    """Конфиг для кластера в JSON. Профиль по умолчанию — cluster: задания его не путают."""
    data = dict(cfg.data, env="cluster")
    return json.dumps(data, ensure_ascii=False, indent=2) + "\n"


def code_uri(cfg: Config, name: str) -> str:
    """Адрес файла кода в том виде, в каком его указывает DAG."""
    return f"s3a://{cfg.bucket}/{CODE_PREFIX}/{name}"


def deploy(cfg: Config, client, dags_bucket: str | None, dry_run: bool) -> list[str]:
    """Собирает и выкладывает файлы; возвращает список того, что выложено (или было бы)."""
    uploaded = []
    with tempfile.TemporaryDirectory(prefix="farecast_deploy_") as temp:
        archive = Path(temp) / ARCHIVE_FILE
        names = build_archive(archive)
        config_path = Path(temp) / CONFIG_FILE
        config_path.write_text(cluster_config(cfg), encoding="utf-8")

        files = [
            (PROJECT_ROOT / PACKAGE / JOB_FILE, cfg.bucket, f"{CODE_PREFIX}/{JOB_FILE}"),
            (archive, cfg.bucket, f"{CODE_PREFIX}/{ARCHIVE_FILE}"),
            (config_path, cfg.bucket, f"{CODE_PREFIX}/{CONFIG_FILE}"),
        ]
        if dags_bucket:
            files.append((DAG_FILE, dags_bucket, f"{DAGS_PREFIX}/{DAG_FILE.name}"))

        print(f"Архив {ARCHIVE_FILE}: {len(names)} файлов, {archive.stat().st_size / 1024:.0f} КБ")
        for source, bucket, key in files:
            if not dry_run:
                client.upload_file(str(source), bucket, key)
            uploaded.append(f"s3://{bucket}/{key}")
            print(f"  {'было бы выложено' if dry_run else 'выложено'}: s3://{bucket}/{key}")
    return uploaded


def main() -> None:
    parser = argparse.ArgumentParser(description="Выкладка кода FareCast в Object Storage")
    add_common_args(parser)
    parser.add_argument("--dags-bucket", help="бакет Managed Airflow, куда положить DAG")
    parser.add_argument("--dry-run", action="store_true", help="ничего не выкладывать")
    args = parser.parse_args()

    # Выкладка всегда для кластера: проверяем профиль cluster, в том числе что задан бакет.
    try:
        cfg = load_config(args.config, args.env or "cluster")
    except ValueError as error:
        sys.exit(f"Ошибка: {error}")
    client = None if args.dry_run else s3_client(cfg)
    try:
        deploy(cfg, client, args.dags_bucket, args.dry_run)
    except (BotoCoreError, ClientError) as error:
        sys.exit(f"Ошибка выкладки: {error}")
    print(f"Главный файл заданий: {code_uri(cfg, JOB_FILE)}")


if __name__ == "__main__":
    main()
