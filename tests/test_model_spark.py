"""Признаки, обучение и оценка в Spark. Запуск: docker compose run --rm spark pytest

Синтетические поездки проходят все шаги подряд: ingest, transform, features, train, evaluate.
Стоимость поездки зависит от расстояния и аэропорта, поэтому модели есть чему научиться,
а результат можно сравнить с заранее известными числами.
"""

import json
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from src import job
from src.common.config import load_config
from src.common.steps import StepError
from src.etl import ingest, transform
from src.features import build_features
from src.features.build_features import FEATURE_COLUMNS, TABLE_SCHEMA
from src.train import evaluate, train
from tests.raw_data import ZONES_CSV, no_details, trip, write_manifest, write_trips, write_zones
from tests.test_config import write_config

ZONES = (
    ZONES_CSV
    + '132,"Queens","JFK Airport","Airports"\r\n'
    + '236,"Manhattan","Upper East Side North","Yellow Zone"\r\n'
)
ROUTES = [(142, 236), (236, 142), (142, 132), (132, 142), (236, 236)]


def priced_trip(month, index):
    """Поездка, стоимость которой зависит от расстояния и от того, едет ли она в аэропорт."""
    pickup_zone, dropoff_zone = ROUTES[index % len(ROUTES)]
    distance = 0.5 + (index % 20) * 0.75
    airport = 132 in (pickup_zone, dropoff_zone)
    pickup = datetime(2023, month, 1 + index % 27, index % 24, index % 60)
    return trip(
        tpep_pickup_datetime=pickup,
        tpep_dropoff_datetime=pickup + timedelta(minutes=4 + distance * 3),
        trip_distance=distance,
        PULocationID=pickup_zone,
        DOLocationID=dropoff_zone,
        total_amount=round(5 + 3 * distance + (20 if airport else 0), 2),
        payment_type=1 + index % 2,
    )


def build_raw(cfg, rows_per_month=400):
    january = [priced_trip(1, i) for i in range(rows_per_month)]
    january.append(
        no_details(
            tpep_pickup_datetime=datetime(2023, 1, 20, 9, 0),
            tpep_dropoff_datetime=datetime(2023, 1, 20, 9, 15),
        )
    )
    february = [priced_trip(2, i) for i in range(rows_per_month)]
    # маршрут, которого не было в январе: средней по нему нет, берётся общая
    february.append(
        trip(
            tpep_pickup_datetime=datetime(2023, 2, 5, 10, 0),
            tpep_dropoff_datetime=datetime(2023, 2, 5, 10, 15, 30),
            PULocationID=1,
        )
    )
    write_trips(cfg, (2023, 1), "v1", january)
    write_trips(cfg, (2023, 2), "v2", february)
    write_zones(cfg, ZONES)
    write_manifest(cfg, cfg.months)


@pytest.fixture(scope="module")
def config_path(tmp_path_factory):
    root = tmp_path_factory.mktemp("model")

    def change(data):
        local = data["profiles"]["local"]
        local["root"] = (root / "data").as_posix()
        local["months"] = ["2023-01", "2023-02"]
        local["split"] = {"train_end": "2023-01", "test_start": "2023-02"}
        local["train"] = {
            "sample_fraction": 1.0,
            "gbt": {"max_iter": 10, "max_depth": 4, "max_bins": 32, "step_size": 0.3},
        }

    return write_config(root, change)


@pytest.fixture(scope="module")
def pipeline(spark, config_path):
    """Все шаги на синтетических данных; отчёты шагов по именам."""
    cfg = load_config(config_path, "local")
    build_raw(cfg)
    reports = {"ingest": ingest.run_ingest(spark, cfg, cfg.months)}
    assert reports["ingest"]["status"] == "ok", reports["ingest"]["problems"]
    reports["transform"] = transform.run_transform(spark, cfg, cfg.months)
    reports["features"] = build_features.run_features(spark, cfg, cfg.months)
    reports["train"] = train.run_train(spark, cfg, cfg.months)
    reports["evaluate"] = evaluate.run_evaluate(spark, cfg, cfg.months)
    return cfg, reports


def features_table(spark, cfg):
    return spark.read.schema(TABLE_SCHEMA).parquet(cfg.features_path)


# --- Признаки ---


def test_features_are_written_for_every_clean_trip(spark, pipeline):
    cfg, reports = pipeline
    table = features_table(spark, cfg)

    assert table.count() == reports["transform"]["totals"]["rows_out"] == 802
    written = spark.read.parquet(cfg.features_path)
    assert [(f.name, f.dataType) for f in written.schema.fields] == [
        (f.name, f.dataType) for f in TABLE_SCHEMA.fields
    ]
    split = reports["features"]["split"]
    assert (split["train_rows"], split["test_rows"]) == (401, 401)


def test_order_time_features(spark, pipeline):
    cfg, _ = pipeline
    table = features_table(spark, cfg)

    # день недели как в Spark: 1 — воскресенье, 7 — суббота
    expected = set()
    for index in range(400):
        pickup = priced_trip(1, index)["tpep_pickup_datetime"]
        expected.add(
            (pickup.hour, pickup.isoweekday() % 7 + 1, priced_trip(1, index)["trip_distance"])
        )
    january = table.filter("month = 1 and payment_type != 0")
    found = {(r["pickup_hour"], r["pickup_weekday"], r["trip_distance"]) for r in january.collect()}
    assert found == expected
    assert table.filter("is_weekend != cast(pickup_weekday in (1, 7) as int)").count() == 0
    assert {(r["pickup_month"], r["period_index"]) for r in january.collect()} == {(1, 12)}
    to_airport = table.filter("dropoff_location_id = 132").first()
    assert (to_airport["dropoff_airport"], to_airport["pickup_airport"]) == (1, 0)
    assert table.filter("same_zone = 1").count() == 160
    unknown = table.filter("payment_type = 0").first()
    assert unknown["passenger_count"] == -1


def test_mean_costs_come_from_train_months_only(spark, pipeline):
    cfg, reports = pipeline
    encodings = reports["features"]["encodings"]
    assert encodings["computed_on"] == ["2023-01"]
    routes = spark.read.parquet(cfg.encoding_path("route_mean_total"))
    # пять маршрутов синтетических поездок; поездка без деталей едет по одному из них
    assert routes.count() == 5

    table = features_table(spark, cfg)
    unseen = table.filter("month = 2 and pickup_location_id = 1").first()
    assert unseen["route_mean_total"] == pytest.approx(encodings["overall_mean"])
    # сглаживание: (сумма + k * общая средняя) / (число поездок + k)
    january = table.filter("month = 1 and pickup_location_id = 236 and dropoff_location_id = 236")
    totals = [row["total_amount"] for row in january.collect()]
    smoothing = encodings["smoothing"]
    expected = (sum(totals) + smoothing * encodings["overall_mean"]) / (len(totals) + smoothing)
    assert january.first()["route_mean_total"] == pytest.approx(expected)


# --- Обучение и оценка ---


def test_models_are_saved(pipeline):
    cfg, reports = pipeline
    models = reports["train"]["models"]

    assert reports["train"]["train_rows"] == 401
    for name in train.MODEL_NAMES:
        assert Path(cfg.model_path(name), "metadata").is_dir()
    importances = models["gbt"]["feature_importances"]
    assert set(importances) == set(FEATURE_COLUMNS)
    assert sum(importances.values()) == pytest.approx(1.0)
    assert importances["trip_distance"] > 0.1


def test_models_beat_route_mean(pipeline):
    _, reports = pipeline
    metrics = reports["evaluate"]["metrics"]

    assert reports["evaluate"]["test_months"] == ["2023-02"]
    for name in ("gbt", "linear", "route_mean"):
        assert metrics[name]["rows"] == 401
        assert set(metrics[name]["by_month"]) == {"2023-02"}
    # стоимость линейно зависит от расстояния и аэропорта: обе модели почти точны
    assert metrics["linear"]["r2"] > 0.95
    assert metrics["gbt"]["r2"] > 0.9
    assert metrics["gbt"]["mae"] < metrics["route_mean"]["mae"]


def test_metrics_and_plots_are_saved(pipeline):
    cfg, reports = pipeline

    saved = json.loads(Path(cfg.model_path("metrics.json")).read_text(encoding="utf-8"))
    assert saved["metrics"] == reports["evaluate"]["metrics"]
    plots = sorted(path.name for path in Path(cfg.model_path("plots")).glob("*.png"))
    assert plots == [
        "actual_vs_predicted.png",
        "feature_importance.png",
        "mae_by_month.png",
        "residuals.png",
    ]


# --- Порядок шагов ---


@pytest.mark.parametrize(
    "step, run, previous",
    [
        ("features", build_features.run_features, "transform"),
        ("train", train.run_train, "features"),
        ("evaluate", evaluate.run_evaluate, "train"),
    ],
)
def test_step_needs_previous_step(spark, tmp_path, step, run, previous):
    def change(data):
        data["profiles"]["local"]["root"] = (tmp_path / "data").as_posix()

    cfg = load_config(write_config(tmp_path, change), "local")

    with pytest.raises(StepError, match=f"нет файла .*{previous}.json"):
        run(spark, cfg, cfg.months)


# --- Точка входа заданий на кластере ---


def test_job_reads_config_through_spark(spark, pipeline, tmp_path):
    """На кластере конфиг лежит в бакете: job.py читает его через файловую систему Hadoop."""
    cfg, _ = pipeline
    path = tmp_path / "config.json"
    path.write_text(json.dumps(cfg.data), encoding="utf-8")

    session, loaded = job.prepare(path.as_uri(), "local", "farecast-test")
    assert session is spark
    assert loaded.data == cfg.data and loaded.env == "local"


def test_job_runs_steps_in_one_session(spark, pipeline, capsys):
    cfg, _ = pipeline
    job.run_steps(spark, cfg, ["features"])
    assert "=== features: профиль local, месяцев 2" in capsys.readouterr().out


def test_job_stops_on_failed_step(spark, tmp_path):
    def change(data):
        data["profiles"]["local"]["root"] = (tmp_path / "data").as_posix()

    cfg = load_config(write_config(tmp_path, change), "local")
    with pytest.raises(job.JobError, match="шаг transform: нет файла"):
        job.run_steps(spark, cfg, ["transform", "features"])
