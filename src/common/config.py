"""Чтение конфигурации проекта FareCast.

Используемые библиотеки: pyyaml (разбор YAML), python-dotenv (загрузка .env при локальном запуске).
На кластере обе библиотеки не обязательны: файла .env там нет, доступ даёт сервисный аккаунт, а
конфиг выкладывается в бакет в JSON (src/deploy.py), потому что PyYAML в списке пакетов образа
Data Processing 2.1 не указан.

Все скрипты проекта получают настройки одинаково:

    from src.common.config import add_common_args, load_config

    parser = argparse.ArgumentParser()
    add_common_args(parser)
    args = parser.parse_args()
    cfg = load_config(args.config, args.env)

Один и тот же код работает локально и на кластере: меняется только профиль (local, local_dag,
local_full или cluster).
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from typing import Any, Tuple

try:
    import yaml
except ImportError:  # на кластере пакета может не быть: там конфиг в JSON
    yaml = None

try:
    from dotenv import load_dotenv
except ImportError:  # на кластере пакета может не быть
    load_dotenv = None

DEFAULT_CONFIG_PATH = "configs/config.yaml"
ENV_VARIABLE = "FARECAST_ENV"
LAYERS = ("raw", "processed", "features", "models", "reports")

# Раскладка слоя raw: месячные файлы, справочник зон и описание загруженного
RAW_TRIPS_DIR = "trips"
RAW_ZONES_DIR = "zones"
RAW_MANIFEST = "manifest.json"

# Раскладка слоя processed: очищенные поездки и справочник зон в Parquet
PROCESSED_TRIPS_DIR = "trips"
PROCESSED_ZONES_DIR = "zones"

# Раскладка слоя features: признаки поездок и средние стоимости по маршрутам и зонам
FEATURES_TRIPS_DIR = "trips"
ENCODINGS_DIR = "encodings"

Month = Tuple[int, int]  # (год, месяц)


def parse_month(value: str) -> Month:
    """Преобразует строку «ГГГГ-ММ» в пару (год, месяц)."""
    try:
        year_text, month_text = str(value).split("-")
        year, month = int(year_text), int(month_text)
    except ValueError as error:
        raise ValueError(f"Месяц должен быть в формате ГГГГ-ММ, получено: {value!r}") from error
    if not 1 <= month <= 12:
        raise ValueError(f"Номер месяца вне диапазона 1–12: {value!r}")
    return year, month


def format_month(month: Month) -> str:
    """Преобразует пару (год, месяц) обратно в строку «ГГГГ-ММ»."""
    return f"{month[0]}-{month[1]:02d}"


def format_int(value: int) -> str:
    """Число с пробелами между разрядами для вывода в консоль: 3 066 766."""
    return f"{value:,}".replace(",", " ")


def month_range(start: str, end: str) -> list[Month]:
    """Возвращает все месяцы от start до end включительно."""
    first, last = parse_month(start), parse_month(end)
    if first > last:
        raise ValueError(f"Начало периода {start} позже конца {end}")
    months = []
    year, month = first
    while (year, month) <= last:
        months.append((year, month))
        year, month = (year + 1, 1) if month == 12 else (year, month + 1)
    return months


@dataclass(frozen=True)
class Config:
    """Настройки проекта для выбранного профиля запуска."""

    env: str
    data: dict[str, Any]

    @property
    def profile(self) -> dict[str, Any]:
        return self.data["profiles"][self.env]

    # --- Хранилище ---

    @property
    def bucket(self) -> str:
        return self.data["storage"].get("bucket") or ""

    @property
    def endpoint(self) -> str:
        return self.data["storage"]["endpoint"]

    @property
    def region(self) -> str:
        return self.data["storage"]["region"]

    @property
    def root(self) -> str:
        """Корень данных: локальная папка или s3a://<бакет>."""
        return str(self.profile["root"]).format(bucket=self.bucket).rstrip("/")

    @property
    def uses_object_storage(self) -> bool:
        return self.root.startswith("s3a://")

    def path(self, layer: str, *parts: str) -> str:
        """Путь к слою данных: cfg.path("processed") или cfg.path("models", "metrics.json")."""
        if layer not in LAYERS:
            raise ValueError(f"Неизвестный слой {layer!r}, доступны: {', '.join(LAYERS)}")
        return "/".join([self.root, self.data["layers"][layer], *parts])

    # --- Период и источник ---

    @property
    def months(self) -> list[Month]:
        """Месяцы, которые обрабатывает текущий профиль."""
        months = self.profile.get("months", "all")
        if months == "all":
            return month_range(self.data["period"]["start"], self.data["period"]["end"])
        if not isinstance(months, list) or not months:
            raise ValueError(
                f"В профиле {self.env!r} months должен быть словом all или непустым списком месяцев"
            )
        months = [parse_month(value) for value in months]
        if len(set(months)) != len(months):
            raise ValueError(f"В профиле {self.env!r} месяцы повторяются")
        return months

    def trips_url(self, year: int, month: int) -> str:
        """Адрес месячного файла поездок на сайте TLC."""
        template = self.data["source"]["trips_template"]
        return f"{self.data['source']['base_url']}/{template.format(year=year, month=month)}"

    @property
    def zones_url(self) -> str:
        """Адрес справочника зон на сайте TLC."""
        return f"{self.data['source']['base_url']}/{self.data['source']['zones_path']}"

    def trips_file_name(self, year: int, month: int) -> str:
        """Имя месячного файла, такое же, как на сайте TLC."""
        return self.data["source"]["trips_template"].format(year=year, month=month).split("/")[-1]

    @property
    def zones_file_name(self) -> str:
        return self.data["source"]["zones_path"].split("/")[-1]

    def raw_trips_path(self, year: int, month: int) -> str:
        """Полный путь к месячному файлу в слое raw."""
        return self.path("raw", RAW_TRIPS_DIR, self.trips_file_name(year, month))

    @property
    def raw_zones_path(self) -> str:
        """Полный путь к справочнику зон в слое raw."""
        return self.path("raw", RAW_ZONES_DIR, self.zones_file_name)

    @property
    def raw_manifest_path(self) -> str:
        """Описание загруженных файлов, которое ведёт download.py."""
        return self.path("raw", RAW_MANIFEST)

    # --- Результаты шагов ---

    @property
    def trips_path(self) -> str:
        """Очищенные поездки: Parquet с партициями year=/month=."""
        return self.path("processed", PROCESSED_TRIPS_DIR)

    @property
    def zones_path(self) -> str:
        """Справочник зон в Parquet."""
        return self.path("processed", PROCESSED_ZONES_DIR)

    @property
    def features_path(self) -> str:
        """Признаки и целевая переменная: Parquet с партициями year=/month=."""
        return self.path("features", FEATURES_TRIPS_DIR)

    def encoding_path(self, name: str) -> str:
        """Средняя стоимость по маршруту или зоне, посчитанная по месяцам обучения."""
        return self.path("features", ENCODINGS_DIR, name)

    def model_path(self, name: str) -> str:
        """Сохранённая модель (PipelineModel Spark ML)."""
        return self.path("models", name)

    def report_path(self, step: str) -> str:
        """Отчёт шага с цифрами прогона: cfg.report_path("ingest") -> reports/ingest.json."""
        return self.path("reports", f"{step}.json")

    # --- Обработка и обучение ---

    @property
    def spark(self) -> dict[str, Any]:
        return self.profile.get("spark", {})

    @property
    def compression(self) -> str:
        return self.data["parquet"]["compression"]

    @property
    def split(self) -> dict[str, str]:
        """Граница обучения и теста. Профиль может задать свою: локальный сэмпл короче периода."""
        return {**self.data["split"], **(self.profile.get("split") or {})}

    @property
    def train_end(self) -> Month:
        """Последний месяц обучения."""
        return parse_month(self.split["train_end"])

    @property
    def test_start(self) -> Month:
        """Первый месяц теста."""
        return parse_month(self.split["test_start"])

    @property
    def cleaning(self) -> dict[str, Any]:
        """Пороги правил очистки."""
        return self.data["cleaning"]

    @property
    def train(self) -> dict[str, Any]:
        """Параметры обучения. Профиль может переопределить любой из них."""
        return {**self.data["train"], **(self.profile.get("train") or {})}

    @property
    def train_sample_fraction(self) -> float:
        return float(self.train["sample_fraction"])

    @property
    def seed(self) -> int:
        return int(self.train["seed"])


def parse_config(text: str, source: str) -> dict[str, Any]:
    """Разбирает текст конфига: JSON для файлов .json, иначе YAML."""
    if source.endswith(".json"):
        data = json.loads(text)
    elif yaml is None:
        raise ValueError(
            f"Для чтения {source} нужен пакет pyyaml; на кластере конфиг читается из JSON"
        )
    else:
        data = yaml.safe_load(text)
    if not isinstance(data, dict):
        raise ValueError(f"В {source} нет настроек: ожидался словарь верхнего уровня")
    return data


def load_config(path: str = DEFAULT_CONFIG_PATH, env: str | None = None) -> Config:
    """Читает конфиг из файла (YAML или JSON) и выбирает профиль запуска.

    Профиль берётся по убыванию приоритета: аргумент env, переменная окружения FARECAST_ENV,
    ключ env в файле конфигурации.
    """
    with open(path, encoding="utf-8") as file:
        return config_from_text(file.read(), path, env)


def config_from_text(text: str, source: str, env: str | None = None) -> Config:
    """Конфиг из уже прочитанного текста: так его получает задание на кластере из бакета."""
    # Локально подхватываем .env с ключами доступа. Уже заданные переменные не перезаписываются.
    if load_dotenv is not None:
        load_dotenv()

    data = parse_config(text, source)
    env = env or os.environ.get(ENV_VARIABLE) or data.get("env", "local")
    profiles = data.get("profiles", {})
    if env not in profiles:
        raise ValueError(f"Профиль {env!r} не найден в {source}, доступны: {', '.join(profiles)}")

    cfg = Config(env=env, data=data)
    if "{bucket}" in str(cfg.profile["root"]) and not cfg.bucket:
        raise ValueError(f"Для профиля {env!r} нужно указать storage.bucket в {source}")
    # Ранняя проверка периода и списка месяцев: ошибка в конфиге видна до запуска Spark.
    month_range(data["period"]["start"], data["period"]["end"])
    cfg.months
    if cfg.train_end >= cfg.test_start:
        raise ValueError(
            f"В профиле {env!r} тест должен начинаться после обучения: "
            f"train_end {cfg.split['train_end']}, test_start {cfg.split['test_start']}"
        )
    return cfg


def add_common_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Добавляет аргументы, общие для всех скриптов проекта."""
    parser.add_argument("--config", default=DEFAULT_CONFIG_PATH, help="путь к файлу конфигурации")
    parser.add_argument(
        "--env",
        default=None,
        help="профиль запуска: local, local_dag, local_full или cluster; "
        f"по умолчанию — {ENV_VARIABLE}",
    )
    return parser


def month_argument(value: str) -> Month:
    """Месяц из командной строки. Ошибку формата argparse покажет одной строкой."""
    try:
        return parse_month(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error))


def add_months_arg(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Добавляет аргумент --months: обработать указанные месяцы вместо списка из профиля."""
    parser.add_argument(
        "--months",
        nargs="+",
        action="extend",  # аргумент можно указать несколько раз: списки складываются
        type=month_argument,
        metavar="ГГГГ-ММ",
        help="месяцы вместо списка из профиля",
    )
    return parser


def selected_months(args: argparse.Namespace, cfg: Config) -> list[Month]:
    """Месяцы из аргумента --months (повторы убираются) или из профиля."""
    if args.months:
        return list(dict.fromkeys(args.months))
    return cfg.months
