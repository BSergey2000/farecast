"""Выкладка кода в бакет: состав архива, конфиг для кластера, что и куда загружается."""

import json
import zipfile

import pytest

from src import deploy
from src.common.config import config_from_text, load_config
from tests.test_config import write_config


class FakeClient:
    """Подмена клиента boto3: запоминает, что и куда загружено."""

    def __init__(self):
        self.uploads = {}

    def upload_file(self, source, bucket, key):
        with open(source, "rb") as file:
            self.uploads[f"{bucket}/{key}"] = file.read()


@pytest.fixture
def cluster_cfg(tmp_path):
    def set_bucket(data):
        data["storage"]["bucket"] = "farecast-bucket"

    return load_config(write_config(tmp_path, set_bucket), "cluster")


def test_archive_holds_project_sources(tmp_path):
    target = tmp_path / "farecast.zip"
    names = deploy.build_archive(target)

    with zipfile.ZipFile(target) as archive:
        assert sorted(archive.namelist()) == sorted(names)
    assert {"src/job.py", "src/common/config.py", "src/etl/transform.py"} <= set(names)
    assert all(name.startswith("src/") and name.endswith(".py") for name in names)
    assert not any("__pycache__" in name for name in names)


def test_cluster_config_is_json_with_cluster_profile(cluster_cfg):
    text = deploy.cluster_config(cluster_cfg)

    assert json.loads(text)["env"] == "cluster"
    cfg = config_from_text(text, "config.json", "cluster")
    assert cfg.env == "cluster" and cfg.root == "s3a://farecast-bucket"
    assert len(cfg.months) == 36


def test_deploy_uploads_code_config_and_dag(cluster_cfg):
    client = FakeClient()
    uploaded = deploy.deploy(cluster_cfg, client, "airflow-dags", dry_run=False)

    assert sorted(client.uploads) == [
        "airflow-dags/dags/farecast_pipeline.py",
        "farecast-bucket/code/config.json",
        "farecast-bucket/code/farecast.zip",
        "farecast-bucket/code/job.py",
    ]
    assert uploaded[0] == "s3://farecast-bucket/code/job.py"
    with open("src/job.py", "rb") as file:
        assert client.uploads["farecast-bucket/code/job.py"] == file.read()
    assert deploy.code_uri(cluster_cfg, "job.py") == "s3a://farecast-bucket/code/job.py"


def test_dry_run_uploads_nothing(cluster_cfg):
    uploaded = deploy.deploy(cluster_cfg, None, None, dry_run=True)
    assert len(uploaded) == 3


def test_deploy_needs_bucket(tmp_path, monkeypatch):
    def clear_bucket(data):
        data["storage"]["bucket"] = ""

    config = write_config(tmp_path, clear_bucket)
    monkeypatch.setattr("sys.argv", ["deploy", "--dry-run", "--config", config])
    with pytest.raises(SystemExit, match="storage.bucket"):
        deploy.main()
