"""DAG farecast_pipeline: полный прогон FareCast на временном кластере Yandex Data Processing.

    create_cluster → etl → features → train → evaluate → delete_cluster

Используемые библиотеки: Apache Airflow и провайдер apache-airflow-providers-yandex. Операторы
берутся из airflow.providers.yandex.operators.dataproc: модуль yandexcloud_dataproc, который
встречается в старых инструкциях, удалён в версии провайдера 4.0.0.

Кластер живёт только во время прогона. Удаление оформлено как teardown-задача: оно выполняется,
даже если упал любой шаг, а сам прогон при этом остаётся помеченным как неудачный. Если не
удалось удалить кластер, прогон тоже помечается неудачным: кластер не останется работать незаметно.
Если упало само создание кластера, удалять нечего, но в консоли стоит проверить, что кластер
не остался в каталоге в состоянии ошибки.

Каждый шаг — задание PySpark на кластере. Главный файл задания — code/job.py, код проекта
приходит архивом code/farecast.zip, конфиг — code/config.json; всё это выкладывает в бакет
python -m src.deploy. SparkSession создаёт job.py, доступ к бакету по s3a даёт сервисный аккаунт
кластера, ключей в DAG и в заданиях нет.

Что нужно один раз до запуска:
  1. Данные в слое raw: python -m src.etl.download --env cluster.
  2. Код и конфиг в бакете: python -m src.deploy (с --dags-bucket — заодно и этот файл).
  3. Переменные Airflow (Admin → Variables или секреты Lockbox):
       farecast_bucket              — бакет проекта;
       farecast_folder_id           — каталог, в котором создаётся кластер;
       farecast_subnet_id           — подсеть в зоне ZONE с NAT-шлюзом;
       farecast_service_account_id  — сервисный аккаунт кластера: роли dataproc.agent и
                                      dataproc.provisioner, чтение и запись в бакет проекта;
       farecast_ssh_public_key      — открытый SSH-ключ для хостов кластера.
     Значения подставляются шаблонами при запуске задач, а не при разборе файла DAG.

Запуск: вручную из интерфейса Airflow (расписания нет).
"""

from __future__ import annotations

from datetime import datetime, timedelta

from airflow import DAG
from airflow.providers.yandex.operators.dataproc import (
    DataprocCreateClusterOperator,
    DataprocCreatePysparkJobOperator,
    DataprocDeleteClusterOperator,
)

# --- Кластер: минимальная конфигурация для полного периода ---
# Лёгкий кластер: только YARN и Spark, без HDFS и подкластера хранения. Данные лежат в бакете.
# На лёгком кластере задания по умолчанию идут в режиме client: драйвер работает на мастере.
ZONE = "ru-central1-a"
IMAGE_VERSION = "2.1"  # Spark 3.3.2 и Python 3.8 — те же версии, что в локальном окружении
MASTER_PRESET = "s2.small"  # 4 vCPU, 16 ГБ: на мастере работает драйвер
COMPUTE_PRESET = "s2.small"  # 4 vCPU, 16 ГБ
COMPUTE_HOSTS = 2
DISK_TYPE = "network-ssd"
MASTER_DISK_GB = 40
COMPUTE_DISK_GB = 64  # сюда Spark сбрасывает кеш и данные shuffle, которые не помещаются в память

# --- Код в бакете (выкладывает src/deploy.py) ---
CODE = "s3a://{{ var.value.farecast_bucket }}/code"
CONFIG = CODE + "/config.json"

# Идентификатор кластера, который вернула задача create_cluster
CLUSTER_ID = "{{ ti.xcom_pull(task_ids='create_cluster', key='cluster_id') }}"


class CreateClusterOperator(DataprocCreateClusterOperator):
    """Создание кластера; идентификаторы облака подставляются из переменных Airflow при запуске.

    В самом операторе провайдера шаблоны не поддерживаются ни в одном параметре.
    """

    template_fields = (
        "folder_id",
        "subnet_id",
        "service_account_id",
        "s3_bucket",
        "ssh_public_keys",
    )


class PysparkJobOperator(DataprocCreatePysparkJobOperator):
    """Задание PySpark; адреса файлов в бакете подставляются из переменных Airflow при запуске."""

    template_fields = (
        *DataprocCreatePysparkJobOperator.template_fields,
        "main_python_file_uri",
        "python_file_uris",
        "args",
    )


def spark_job(task_id: str, steps: list[str], timeout_hours: int) -> PysparkJobOperator:
    """Шаг пайплайна как задание PySpark: job.py выполняет перечисленные шаги по порядку."""
    return PysparkJobOperator(
        task_id=task_id,
        name=f"farecast-{task_id}",
        cluster_id=CLUSTER_ID,
        main_python_file_uri=CODE + "/job.py",
        python_file_uris=[CODE + "/farecast.zip"],
        args=["--steps", *steps, "--config", CONFIG, "--env", "cluster"],
        # Зависшее задание не держит кластер: по тайм-ауту задача падает и кластер удаляется.
        execution_timeout=timedelta(hours=timeout_hours),
    )


with DAG(
    dag_id="farecast_pipeline",
    description="ETL, признаки, обучение и оценка моделей стоимости поездки на Data Processing",
    start_date=datetime(2026, 12, 1),
    schedule=None,
    catchup=False,
    max_active_runs=1,  # два прогона одновременно — два кластера
    # Общего тайм-аута у прогона нет: по нему Airflow пропустил бы и удаление кластера.
    # Время ограничено тайм-аутами шагов.
    default_args={"owner": "farecast", "retries": 0},  # повтор шага на кластере стоит денег
    tags=["farecast", "dataproc"],
) as dag:
    create_cluster = CreateClusterOperator(
        task_id="create_cluster",
        cluster_name="farecast",
        cluster_description="FareCast: временный кластер на время прогона DAG",
        cluster_image_version=IMAGE_VERSION,
        folder_id="{{ var.value.farecast_folder_id }}",
        subnet_id="{{ var.value.farecast_subnet_id }}",
        service_account_id="{{ var.value.farecast_service_account_id }}",
        ssh_public_keys=["{{ var.value.farecast_ssh_public_key }}"],
        s3_bucket="{{ var.value.farecast_bucket }}",
        zone=ZONE,
        services=["YARN", "SPARK"],
        masternode_resource_preset=MASTER_PRESET,
        masternode_disk_type=DISK_TYPE,
        masternode_disk_size=MASTER_DISK_GB,
        datanode_count=0,
        computenode_resource_preset=COMPUTE_PRESET,
        computenode_disk_type=DISK_TYPE,
        computenode_disk_size=COMPUTE_DISK_GB,
        computenode_count=COMPUTE_HOSTS,
        labels={"project": "farecast"},
    )

    etl = spark_job("etl", ["ingest", "transform"], timeout_hours=2)
    features = spark_job("features", ["features"], timeout_hours=1)
    train = spark_job("train", ["train"], timeout_hours=3)
    evaluate = spark_job("evaluate", ["evaluate"], timeout_hours=1)

    delete_cluster = DataprocDeleteClusterOperator(
        task_id="delete_cluster",
        cluster_id=CLUSTER_ID,
        # Повтор удаления ничего не стоит, а случайный сбой API не должен оставить кластер.
        retries=3,
        retry_delay=timedelta(minutes=2),
    )

    create_cluster >> etl >> features >> train >> evaluate >> delete_cluster
    # Удаление — teardown для создания: выполняется после любого исхода шагов, если кластер
    # был создан. Сбой самого удаления делает прогон неудачным.
    delete_cluster.as_teardown(setups=create_cluster, on_failure_fail_dagrun=True)
