"""Проверка DAG farecast_local: файл импортируется, задачи идут в нужном порядке, команды верные.

Airflow не входит в зависимости проекта, поэтому без него тесты пропускаются. Запуск в
контейнере с локальным Airflow:

    docker compose run --rm airflow /opt/airflow-venv/bin/python -m pytest -q -p no:cacheprovider \
        tests/test_dag_local.py tests/test_dag.py
"""

from pathlib import Path

import pytest

pytest.importorskip("airflow")

from airflow.models import DagBag  # noqa: E402

from src.common.config import load_config  # noqa: E402

DAG_FILE = Path(__file__).resolve().parent.parent / "dags" / "farecast_local.py"
ORDER = ["download", "etl", "features", "train", "evaluate"]


@pytest.fixture(scope="module")
def dag():
    bag = DagBag(dag_folder=str(DAG_FILE), include_examples=False)
    assert not bag.import_errors
    return bag.dags["farecast_local"]


def render(dag, task_id, env):
    command = dag.get_task(task_id).bash_command
    return dag.get_template_env().from_string(command).render(params={"env": env})


def test_tasks_run_in_order(dag):
    assert sorted(dag.task_ids) == sorted(ORDER)
    for upstream, downstream in zip(ORDER, ORDER[1:]):
        assert dag.get_task(downstream).upstream_task_ids == {upstream}


def test_manual_runs_only(dag):
    assert dag.schedule_interval is None
    assert dag.max_active_runs == 1


def test_commands_use_project_python_and_profile(dag):
    assert render(dag, "download", "local_dag") == (
        "cd /app && /opt/venv/bin/python -m src.etl.download --env local_dag"
    )
    assert render(dag, "etl", "local_full") == (
        "cd /app && /opt/venv/bin/python -m src.job --steps ingest transform --env local_full"
    )
    for task_id in ORDER[2:]:
        assert f"--steps {task_id} --env local_dag" in render(dag, task_id, "local_dag")


def test_profiles_exist_in_config(dag):
    param = dag.params.get_param("env")
    assert param.value == "local_dag"
    for env in param.schema["enum"]:
        load_config("configs/config.yaml", env)
