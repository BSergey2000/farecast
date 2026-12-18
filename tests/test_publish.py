"""Выгрузка локальных слоёв в бакет: что загружается, что пропускается, что удаляется."""

import hashlib

import pytest
from botocore.exceptions import ClientError

from src import publish
from src.common.config import load_config
from tests.test_config import write_config


def s3_etag(body, part_size):
    """ETag, который выставляет S3 при загрузке целиком или частями по part_size."""
    if len(body) < part_size:
        return hashlib.md5(body).hexdigest()
    parts = [body[start : start + part_size] for start in range(0, len(body), part_size)]
    digests = b"".join(hashlib.md5(part).digest() for part in parts)
    return f"{hashlib.md5(digests).hexdigest()}-{len(parts)}"


class FakeClient:
    """Подмена клиента boto3: бакет — словарь ключ -> содержимое, ETag как у S3."""

    def __init__(self, objects=None, fail_on=None):
        self.objects = dict(objects or {})
        self.uploaded = []
        self.types = {}
        self.fail_on = fail_on

    def upload_file(self, source, bucket, key, ExtraArgs, Config):
        self.types[key] = ExtraArgs["ContentType"]
        if key == self.fail_on:
            raise ClientError({"Error": {"Code": "AccessDenied", "Message": "нет прав"}}, "Put")
        assert Config.multipart_threshold == Config.multipart_chunksize == publish.PART_SIZE
        with open(source, "rb") as file:
            self.objects[key] = file.read()
        self.uploaded.append(key)

    def get_paginator(self, name):
        assert name == "list_objects_v2"
        return self

    def paginate(self, Bucket, Prefix):
        items = [
            {"Key": key, "ETag": f'"{s3_etag(body, publish.PART_SIZE)}"'}
            for key, body in sorted(self.objects.items())
            if key.startswith(Prefix)
        ]
        yield {"Contents": items} if items else {}

    def delete_object(self, Bucket, Key):
        del self.objects[Key]


@pytest.fixture
def cfg(tmp_path):
    root = tmp_path / "data"

    def change(data):
        data["storage"]["bucket"] = "farecast-bucket"
        data["profiles"]["local_full"]["root"] = str(root).replace("\\", "/")

    (root / "models" / "plots").mkdir(parents=True)
    (root / "models" / "metrics.json").write_text('{"rmse": 5.6}', encoding="utf-8")
    (root / "models" / "plots" / "mae.png").write_bytes(b"png")
    (root / "reports").mkdir()
    (root / "reports" / "train.json").write_text('{"status": "ok"}', encoding="utf-8")
    return load_config(write_config(tmp_path, change), "local_full")


def test_uploads_layers_with_bucket_layout(cfg):
    client = FakeClient()
    summary = publish.publish(cfg, client, ["models", "reports"], dry_run=False)

    assert sorted(client.objects) == [
        "models/metrics.json",
        "models/plots/mae.png",
        "reports/train.json",
    ]
    assert client.objects["models/metrics.json"] == b'{"rmse": 5.6}'
    assert summary["uploaded"] == 3 and summary["unchanged"] == 0
    # графики и JSON по публичной ссылке должны открываться в браузере
    assert client.types["models/plots/mae.png"] == "image/png"
    assert client.types["models/metrics.json"] == "application/json"
    assert publish.content_type("raw/zones/taxi_zone_lookup.csv") == "text/csv"
    assert publish.content_type("models/gbt/metadata/part-00000") == "application/octet-stream"


def test_service_files_and_folders_are_skipped(cfg):
    models = cfg.path("models")
    for name in [".metrics.json.crc", "_SUCCESS", "_temporary/0/part-0", ".download_x/f.parquet"]:
        path = publish.Path(models, name)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"x")

    assert sorted(publish.local_files(cfg, ["models"])) == [
        "models/metrics.json",
        "models/plots/mae.png",
    ]


def test_second_run_uploads_only_changed_files(cfg):
    client = FakeClient()
    publish.publish(cfg, client, ["models", "reports"], dry_run=False)
    client.uploaded.clear()

    # Тот же размер, другое содержимое: так меняются метаданные модели после переобучения.
    with open(cfg.path("reports", "train.json"), "w", encoding="utf-8") as file:
        file.write('{"status": "OK"}')
    summary = publish.publish(cfg, client, ["models", "reports"], dry_run=False)

    assert client.uploaded == ["reports/train.json"]
    assert client.objects["reports/train.json"] == b'{"status": "OK"}'
    assert summary["unchanged"] == 2


def test_etag_of_large_file_matches_multipart_upload(tmp_path, monkeypatch):
    monkeypatch.setattr(publish, "PART_SIZE", 4)
    for body in [b"abc", b"abcd", b"abcdefghij"]:
        path = tmp_path / "file.bin"
        path.write_bytes(body)
        assert publish.local_etag(path) == s3_etag(body, 4)
    assert publish.local_etag(path).endswith("-3")


def test_dry_run_changes_nothing(cfg):
    client = FakeClient()
    summary = publish.publish(cfg, client, ["models"], dry_run=True)

    assert client.objects == {} and summary["uploaded"] == 2


def test_extra_files_are_kept_unless_asked(cfg):
    stale = {"models/old-part.parquet": b"old", "raw/trips/keep.parquet": b"raw"}

    client = FakeClient(stale)
    summary = publish.publish(cfg, client, ["models"], dry_run=False)
    assert summary["extra"] == ["models/old-part.parquet"]
    assert "models/old-part.parquet" in client.objects

    client = FakeClient(stale)
    summary = publish.publish(cfg, client, ["models"], dry_run=False, delete_extra=True)
    assert summary["deleted"] == 1
    assert "models/old-part.parquet" not in client.objects
    # слой, который не выгружали, не трогается
    assert "raw/trips/keep.parquet" in client.objects


def test_upload_error_names_the_file(cfg):
    client = FakeClient(fail_on="models/metrics.json")
    with pytest.raises(publish.PublishError, match="models/metrics.json.*нет прав"):
        publish.publish(cfg, client, ["models"], dry_run=False)


def test_missing_layer_or_bucket_is_reported(cfg, tmp_path):
    with pytest.raises(publish.PublishError, match="нет папки"):
        publish.publish(cfg, FakeClient(), ["features"], dry_run=True)

    no_bucket = load_config(
        write_config(tmp_path, lambda data: data["storage"].update(bucket="")), "local_full"
    )
    with pytest.raises(publish.PublishError, match="storage.bucket"):
        publish.publish(no_bucket, FakeClient(), ["models"], dry_run=True)
