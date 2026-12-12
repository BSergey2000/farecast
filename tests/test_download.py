"""Проверки загрузки данных. Сеть и облако не используются: источник и бакет подменяются."""

import io
import json
import shutil
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from botocore.exceptions import ClientError

from src.common.config import load_config
from src.etl import download
from tests.test_config import write_config

ZONES_CSV = (
    "LocationID,Borough,Zone,service_zone\n"
    "1,EWR,Newark Airport,EWR\n"
    "2,Queens,Jamaica Bay,Boro Zone\n"
)


class FakeSource:
    """Подмена сайта TLC: файлы лежат в локальной папке."""

    def __init__(self, root: Path):
        self.root = root
        self.fetched = []
        self.broken = set()
        # Две версии схемы, как в настоящих данных до и после февраля 2023 года
        old = pa.table(
            {
                "VendorID": pa.array([1, 2, 1], pa.int64()),
                "trip_distance": pa.array([1.0, 2.5, 3.1], pa.float64()),
                "airport_fee": pa.array([0.0, 1.25, 0.0], pa.float64()),
            }
        )
        new = pa.table(
            {
                "VendorID": pa.array([2, 1], pa.int32()),
                "trip_distance": pa.array([4.2, 0.7], pa.float64()),
                "Airport_fee": pa.array([0.0, 1.75], pa.float64()),
            }
        )
        pq.write_table(old, root / "yellow_tripdata_2023-01.parquet")
        pq.write_table(new, root / "yellow_tripdata_2023-02.parquet")
        (root / "taxi_zone_lookup.csv").write_text(ZONES_CSV, encoding="utf-8")

    def _path(self, url: str) -> Path:
        name = url.split("/")[-1]
        if name in self.broken:
            raise IOError("источник недоступен")
        return self.root / name

    def remote_size(self, session, url):
        return self._path(url).stat().st_size

    def fetch(self, session, url, target, expected_size):
        self.fetched.append(url.split("/")[-1])
        shutil.copy(self._path(url), target)


class FakeS3:
    """Подмена клиента boto3: объекты хранятся в словаре."""

    def __init__(self):
        self.objects = {}

    def _get(self, bucket, key, operation):
        if (bucket, key) not in self.objects:
            raise ClientError({"Error": {"Code": "404", "Message": "Not Found"}}, operation)
        return self.objects[(bucket, key)]

    def head_object(self, Bucket, Key):
        return {"ContentLength": len(self._get(Bucket, Key, "HeadObject"))}

    def get_object(self, Bucket, Key):
        return {"Body": io.BytesIO(self._get(Bucket, Key, "GetObject"))}

    def upload_file(self, Filename, Bucket, Key):
        self.objects[(Bucket, Key)] = Path(Filename).read_bytes()

    def put_object(self, Bucket, Key, Body):
        self.objects[(Bucket, Key)] = Body


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    monkeypatch.delenv("FARECAST_ENV", raising=False)


@pytest.fixture
def source(tmp_path, monkeypatch):
    root = tmp_path / "source"
    root.mkdir()
    fake = FakeSource(root)
    monkeypatch.setattr(download, "remote_size", fake.remote_size)
    monkeypatch.setattr(download, "fetch", fake.fetch)
    return fake


@pytest.fixture
def cfg(tmp_path):
    def change(data):
        data["profiles"]["local"]["root"] = (tmp_path / "data").as_posix()
        data["storage"]["bucket"] = "example-bucket"

    return load_config(write_config(tmp_path, change), "local")


def test_download_to_local_folder(cfg, source):
    manifest, errors = download.run_download(cfg, cfg.months)

    assert errors == []
    assert Path(cfg.raw_trips_path(2023, 1)).is_file()
    assert Path(cfg.raw_trips_path(2023, 2)).is_file()
    assert Path(cfg.raw_zones_path).is_file()

    assert [entry["month"] for entry in manifest["files"]] == ["2023-01", "2023-02"]
    assert [entry["rows"] for entry in manifest["files"]] == [3, 2]
    assert manifest["totals"]["rows"] == 5
    assert manifest["totals"]["bytes"] == sum(entry["bytes"] for entry in manifest["files"])
    assert manifest["zones"]["rows"] == 2
    assert manifest["zones"]["columns"] == 4

    saved = json.loads(Path(cfg.path("raw", "manifest.json")).read_text(encoding="utf-8"))
    assert saved["totals"] == manifest["totals"]
    # временная папка за собой убрана
    assert not [path for path in Path(cfg.path("raw")).iterdir() if path.name.startswith(".")]


def test_schema_differences_found(cfg, source):
    manifest, _ = download.run_download(cfg, cfg.months)
    differences = {item["column"]: item["variants"] for item in manifest["schema_differences"]}

    assert set(differences) == {"vendorid", "airport_fee"}
    assert [variant["type"] for variant in differences["vendorid"]] == ["int64", "int32"]
    assert [variant["name"] for variant in differences["airport_fee"]] == [
        "airport_fee",
        "Airport_fee",
    ]
    assert differences["airport_fee"][0]["months"] == ["2023-01"]


def test_existing_files_are_not_downloaded_again(cfg, source):
    download.run_download(cfg, cfg.months)
    source.fetched.clear()

    manifest, errors = download.run_download(cfg, cfg.months)
    assert source.fetched == []
    assert errors == []
    assert manifest["totals"]["rows"] == 5

    download.run_download(cfg, cfg.months, force=True)
    assert len(source.fetched) == 3


def test_damaged_file_is_downloaded_again(cfg, source):
    download.run_download(cfg, cfg.months)
    source.fetched.clear()
    Path(cfg.raw_trips_path(2023, 1)).write_bytes(b"PAR1")

    download.run_download(cfg, cfg.months)
    assert source.fetched == ["yellow_tripdata_2023-01.parquet"]


def test_months_from_separate_runs_are_merged(cfg, source):
    download.run_download(cfg, [(2023, 1)])
    manifest, _ = download.run_download(cfg, [(2023, 2)])
    assert [entry["month"] for entry in manifest["files"]] == ["2023-01", "2023-02"]
    assert manifest["totals"]["files"] == 2


def test_error_in_one_file_does_not_stop_others(cfg, source):
    source.broken.add("yellow_tripdata_2023-01.parquet")
    manifest, errors = download.run_download(cfg, cfg.months)

    assert len(errors) == 1 and errors[0].startswith("2023-01")
    assert [entry["month"] for entry in manifest["files"]] == ["2023-02"]
    assert manifest["zones"]["rows"] == 2


def test_download_to_bucket(tmp_path, source, monkeypatch):
    def change(data):
        data["storage"]["bucket"] = "example-bucket"
        data["profiles"]["cluster"]["months"] = ["2023-01", "2023-02"]

    cfg = load_config(write_config(tmp_path, change), "cluster")
    client = FakeS3()
    storage = download.ObjectStorage(client, cfg.bucket, cfg.data["layers"]["raw"])
    monkeypatch.setattr(download, "make_storage", lambda cfg: storage)

    manifest, errors = download.run_download(cfg, cfg.months)
    assert errors == []
    assert set(client.objects) == {
        ("example-bucket", "raw/trips/yellow_tripdata_2023-01.parquet"),
        ("example-bucket", "raw/trips/yellow_tripdata_2023-02.parquet"),
        ("example-bucket", "raw/zones/taxi_zone_lookup.csv"),
        ("example-bucket", "raw/manifest.json"),
    }
    # путь для Spark указывает на тот же объект
    assert (
        cfg.raw_trips_path(2023, 1)
        == "s3a://example-bucket/raw/trips/yellow_tripdata_2023-01.parquet"
    )

    source.fetched.clear()
    download.run_download(cfg, cfg.months)
    assert source.fetched == []


def test_main_downloads_months_from_argument(monkeypatch, capsys):
    calls = []

    def fake_run_download(cfg, months, force=False):
        calls.append((months, force))
        return {"totals": {"files": 0, "rows": 0, "bytes": 0}, "schema_differences": []}, []

    monkeypatch.setattr(download, "run_download", fake_run_download)
    monkeypatch.setattr(
        sys, "argv", ["download", "--env", "local", "--months", "2024-03", "2022-11", "2024-03"]
    )

    download.main()

    # порядок сохраняется, повторы убираются
    assert calls == [([(2024, 3), (2022, 11)], False)]
    assert "месяцев: 2;" in capsys.readouterr().out


def test_schema_differences_reports_missing_column():
    files = [
        {"month": "2023-01", "schema": [{"name": "a", "type": "int64"}]},
        {
            "month": "2023-02",
            "schema": [{"name": "a", "type": "int64"}, {"name": "b", "type": "double"}],
        },
    ]
    differences = download.schema_differences(files)
    assert [item["column"] for item in differences] == ["b"]
    assert differences[0]["variants"][0]["months"] == ["2023-02"]


def test_format_months():
    assert download.format_months(["2023-01"]) == "2023-01"
    assert download.format_months(["2022-01", "2022-02", "2022-03"]) == "2022-01…2022-03 (3)"
