"""Проверки чтения конфигурации. Spark для них не нужен."""

import argparse
import copy

import pytest
import yaml

from src.common.config import (
    add_months_arg,
    load_config,
    month_range,
    parse_month,
    selected_months,
)

CONFIG_PATH = "configs/config.yaml"


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    """Профиль не должен зависеть от переменной окружения разработчика."""
    monkeypatch.delenv("FARECAST_ENV", raising=False)


def write_config(tmp_path, change):
    """Копия рабочего конфига с правкой, применённой функцией change."""
    with open(CONFIG_PATH, encoding="utf-8") as file:
        data = copy.deepcopy(yaml.safe_load(file))
    change(data)
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
    return str(path)


def test_parse_month():
    assert parse_month("2023-02") == (2023, 2)
    with pytest.raises(ValueError):
        parse_month("2023-13")
    with pytest.raises(ValueError):
        parse_month("2023")


def test_month_range_full_period():
    months = month_range("2022-01", "2024-12")
    assert len(months) == 36
    assert months[0] == (2022, 1)
    assert months[12] == (2023, 1)
    assert months[-1] == (2024, 12)
    with pytest.raises(ValueError):
        month_range("2024-02", "2024-01")


def test_local_profile():
    cfg = load_config(CONFIG_PATH, "local")
    assert cfg.months == [(2023, 1), (2023, 2)]
    assert cfg.path("raw") == "data/raw"
    assert cfg.path("models", "metrics.json") == "data/models/metrics.json"
    assert not cfg.uses_object_storage
    assert cfg.spark["master"] == "local[*]"
    # в сэмпле нет второй половины 2024 года, поэтому граница своя
    assert (cfg.train_end, cfg.test_start) == ((2023, 1), (2023, 2))


def test_split_comes_from_profile_or_period(tmp_path):
    def set_bucket(data):
        data["storage"]["bucket"] = "example-bucket"

    cfg = load_config(write_config(tmp_path, set_bucket), "cluster")
    assert (cfg.train_end, cfg.test_start) == ((2024, 6), (2024, 7))

    def overlap(data):
        data["profiles"]["local"]["split"] = {"train_end": "2023-02", "test_start": "2023-02"}

    with pytest.raises(ValueError, match="тест должен начинаться после обучения"):
        load_config(write_config(tmp_path, overlap), "local")


def test_source_urls():
    cfg = load_config(CONFIG_PATH, "local")
    assert cfg.trips_url(2023, 1).endswith("/trip-data/yellow_tripdata_2023-01.parquet")
    assert cfg.zones_url.endswith("/misc/taxi_zone_lookup.csv")


def test_cluster_profile_uses_bucket(tmp_path):
    def set_bucket(data):
        data["storage"]["bucket"] = "example-bucket"

    cfg = load_config(write_config(tmp_path, set_bucket), "cluster")
    assert len(cfg.months) == 36
    assert cfg.uses_object_storage
    assert cfg.path("processed") == "s3a://example-bucket/processed"


def test_cluster_profile_requires_bucket(tmp_path):
    def clear_bucket(data):
        data["storage"]["bucket"] = ""

    with pytest.raises(ValueError, match="storage.bucket"):
        load_config(write_config(tmp_path, clear_bucket), "cluster")


def test_env_variable_selects_profile(tmp_path, monkeypatch):
    def set_bucket(data):
        data["storage"]["bucket"] = "example-bucket"

    monkeypatch.setenv("FARECAST_ENV", "cluster")
    assert load_config(write_config(tmp_path, set_bucket)).env == "cluster"


def test_profile_months_must_be_given_once(tmp_path):
    def set_months(months):
        def change(data):
            data["profiles"]["local"]["months"] = months

        return write_config(tmp_path, change)

    # пустой список, «months:» без значения и один месяц строкой вместо списка
    for months in ([], None, "2023-01"):
        with pytest.raises(ValueError, match="непустым списком месяцев"):
            load_config(set_months(months), "local")
    with pytest.raises(ValueError, match="повторяются"):
        load_config(set_months(["2023-01", "2023-02", "2023-01"]), "local")


def test_months_argument_replaces_profile_months():
    cfg = load_config(CONFIG_PATH, "local")
    parser = add_months_arg(argparse.ArgumentParser())

    assert selected_months(parser.parse_args([]), cfg) == cfg.months
    # порядок сохраняется, повторы убираются
    args = parser.parse_args(["--months", "2024-03", "2022-11", "2024-03"])
    assert selected_months(args, cfg) == [(2024, 3), (2022, 11)]
    # аргумент, указанный дважды, не теряет первый список
    args = parser.parse_args(["--months", "2023-01", "--months", "2023-02"])
    assert selected_months(args, cfg) == [(2023, 1), (2023, 2)]

    with pytest.raises(SystemExit):
        parser.parse_args(["--months", "2024-3х"])


def test_unknown_profile_and_layer():
    with pytest.raises(ValueError, match="Профиль"):
        load_config(CONFIG_PATH, "staging")
    with pytest.raises(ValueError, match="слой"):
        load_config(CONFIG_PATH, "local").path("tmp")


def test_json_config_matches_yaml(tmp_path, monkeypatch):
    """На кластер конфиг уходит в JSON: читается так же, даже если PyYAML не установлен."""
    import json

    from src.common import config

    data = load_config(CONFIG_PATH, "local").data
    path = tmp_path / "config.json"
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

    monkeypatch.setattr(config, "yaml", None)
    cfg = load_config(str(path), "local")
    assert cfg.data == data and cfg.months == [(2023, 1), (2023, 2)]
    with pytest.raises(ValueError, match="нужен пакет pyyaml"):
        load_config(CONFIG_PATH, "local")

    path.write_text("[1, 2]", encoding="utf-8")
    with pytest.raises(ValueError, match="нет настроек"):
        load_config(str(path), "local")


def test_local_full_profile_matches_cluster_split():
    """Весь период на своей машине: те же месяцы, разбиение и доля обучения, что на кластере."""
    full = load_config(CONFIG_PATH, "local_full")
    assert len(full.months) == 36 and full.root == "data"
    assert (full.train_end, full.test_start) == ((2024, 6), (2024, 7))
    assert full.train_sample_fraction == 0.1
    assert full.train["gbt"]["max_iter"] == 50
    assert not full.uses_object_storage


def test_local_dag_profile_is_local_sample_in_own_folder():
    """Прогон DAG в локальном Airflow: сэмпл и настройки как у local, но не в data/."""
    local = load_config(CONFIG_PATH, "local")
    dag = load_config(CONFIG_PATH, "local_dag")
    assert dag.root == "data/dag" and local.root == "data"
    assert dag.months == local.months and dag.split == local.split
    assert dag.train == local.train and dag.spark == local.spark
