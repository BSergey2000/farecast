"""DAG farecast_local: пайплайн FareCast на одной машине, в локальном Airflow.

    download → etl → features → train → evaluate

Это тот же пайплайн, что farecast_pipeline, но без облака: Spark работает в режиме local
внутри контейнера, данные лежат в папке проекта. Поднимается командой
docker compose up -d airflow, интерфейс — http://localhost:8080.

Используемые библиотеки: Apache Airflow (BashOperator). Spark в DAG не импортируется: задача
download запускает python -m src.etl.download, остальные — python -m src.job из окружения
проекта, а SparkSession создаёт сам job.py по настройкам профиля (src/common/spark.py). Ключей
доступа задачам не нужно.

Профиль выбирается параметром env при запуске (Trigger DAG w/ config):
  local_dag   — два месяца, данные в data/dag; прогон занимает несколько минут;
  local_full  — весь период в data/, как в отчёте. Без Airflow эти шаги идут около получаса
                и требуют не меньше 6 ГБ памяти Docker; сам Airflow занимает ещё около 0,9 ГБ.

Шаг download скачивает с сайта TLC только недостающие файлы: то, что уже лежит на месте
и совпадает по размеру с источником, повторно не скачивается.
"""

from __future__ import annotations

from datetime import datetime

from airflow import DAG
from airflow.models.param import Param
from airflow.operators.bash import BashOperator

PYTHON = "/opt/venv/bin/python"  # окружение проекта в образе (Dockerfile)
PROJECT = "/app"  # папка проекта, смонтированная в контейнер
PROFILES = ["local_dag", "local_full"]


def step(task_id: str, module: str, *args: str) -> BashOperator:
    """Задача, которая запускает модуль проекта с профилем из параметра env."""
    command = " ".join([PYTHON, "-m", module, *args, "--env", "{{ params.env }}"])
    return BashOperator(task_id=task_id, bash_command=f"cd {PROJECT} && {command}")


with DAG(
    dag_id="farecast_local",
    description="Пайплайн FareCast на одной машине: Spark local, данные в папке проекта",
    start_date=datetime(2026, 12, 1),
    schedule=None,
    catchup=False,
    max_active_runs=1,  # два прогона одновременно писали бы в одни и те же папки
    default_args={"owner": "farecast", "retries": 0},
    params={
        "env": Param(
            "local_dag",
            enum=PROFILES,
            description="профиль из configs/config.yaml: local_dag — два месяца, "
            "local_full — весь период",
        )
    },
    tags=["farecast", "local"],
) as dag:
    download = step("download", "src.etl.download")
    etl = step("etl", "src.job", "--steps", "ingest", "transform")
    features = step("features", "src.job", "--steps", "features")
    train = step("train", "src.job", "--steps", "train")
    evaluate = step("evaluate", "src.job", "--steps", "evaluate")

    download >> etl >> features >> train >> evaluate
