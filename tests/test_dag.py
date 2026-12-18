"""Проверка DAG farecast_pipeline: файл импортируется, задачи идут в нужном порядке.

Airflow не входит в зависимости проекта, поэтому без него тесты пропускаются. Проверка в
отдельном контейнере с Airflow и провайдером Yandex (версии как в Managed Service for Apache
Airflow) описана в README, раздел «Запуск на кластере».
"""

from pathlib import Path

import pytest

pytest.importorskip("airflow.providers.yandex")

from airflow.models import DagBag  # noqa: E402

DAG_FILE = Path(__file__).resolve().parent.parent / "dags" / "farecast_pipeline.py"
ORDER = ["create_cluster", "etl", "features", "train", "evaluate", "delete_cluster"]
VARIABLES = {
    "farecast_bucket": "farecast-bucket",
    "farecast_folder_id": "folder-1",
    "farecast_subnet_id": "subnet-1",
    "farecast_service_account_id": "sa-1",
    "farecast_ssh_public_key": "ssh-ed25519 AAAA test",
}


@pytest.fixture(scope="module")
def dag():
    bag = DagBag(dag_folder=str(DAG_FILE), include_examples=False)
    assert not bag.import_errors
    # Берём DAG из разобранных файлов: get_dag в Airflow 3 обращается к базе метаданных.
    return bag.dags["farecast_pipeline"]


def render(dag, value):
    """Подставляет в шаблон переменные Airflow так же, как при запуске задачи."""
    context = {"var": {"value": VARIABLES}, "ti": FakeTaskInstance()}
    if isinstance(value, (list, tuple)):
        return [render(dag, item) for item in value]
    return dag.get_template_env().from_string(value).render(**context)


class FakeTaskInstance:
    def xcom_pull(self, task_ids, key):
        assert (task_ids, key) == ("create_cluster", "cluster_id")
        return "cluster-1"


def test_tasks_form_a_chain(dag):
    assert sorted(dag.task_ids) == sorted(ORDER)
    for upstream, downstream in zip(ORDER, ORDER[1:]):
        assert dag.get_task(downstream).upstream_task_ids >= {upstream}
    assert type(dag.timetable).__name__ == "NullTimetable"  # запуск только вручную


def test_cluster_is_always_deleted(dag):
    create, delete = dag.get_task("create_cluster"), dag.get_task("delete_cluster")
    assert create.is_setup and delete.is_teardown
    # сбой удаления виден в статусе прогона, случайный сбой API повторяется
    assert delete.on_failure_fail_dagrun and delete.retries >= 1
    assert dag.dagrun_timeout is None  # по общему тайм-ауту Airflow пропустил бы удаление
    assert render(dag, delete.cluster_id) == "cluster-1"


def test_cluster_parameters_come_from_variables(dag):
    create = dag.get_task("create_cluster")
    assert render(dag, create.folder_id) == "folder-1"
    assert render(dag, create.subnet_id) == "subnet-1"
    assert render(dag, create.service_account_id) == "sa-1"
    assert render(dag, create.ssh_public_keys) == ["ssh-ed25519 AAAA test"]
    assert {"folder_id", "subnet_id", "ssh_public_keys"} <= set(create.template_fields)
    assert create.datanode_count == 0 and list(create.services) == ["YARN", "SPARK"]


@pytest.mark.parametrize(
    "task_id, steps",
    [
        ("etl", ["ingest", "transform"]),
        ("features", ["features"]),
        ("train", ["train"]),
        ("evaluate", ["evaluate"]),
    ],
)
def test_jobs_run_project_steps(dag, task_id, steps):
    job = dag.get_task(task_id)
    code = "s3a://farecast-bucket/code"
    assert render(dag, job.main_python_file_uri) == f"{code}/job.py"
    assert render(dag, job.python_file_uris) == [f"{code}/farecast.zip"]
    assert render(dag, job.args) == [
        "--steps",
        *steps,
        "--config",
        f"{code}/config.json",
        "--env",
        "cluster",
    ]
    assert render(dag, job.cluster_id) == "cluster-1"
    assert job.retries == 0 and job.execution_timeout is not None
