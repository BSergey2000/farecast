"""Чтение конфигурации проекта FareCast.

Используемые библиотеки: pyyaml (разбор YAML), python-dotenv (загрузка .env при локальном запуске).

Все скрипты проекта получают настройки одинаково:

    from src.common.config import add_common_args, load_config

    parser = argparse.ArgumentParser()
    add_common_args(parser)
    args = parser.parse_args()
    cfg = load_config(args.config, args.env)

Один и тот же код работает локально и на кластере: меняется только профиль (local или cluster).
"""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from typing import Any

import yaml
from dotenv import load_dotenv

DEFAULT_CONFIG_PATH = "configs/config.yaml"
ENV_VARIABLE = "FARECAST_ENV"
LAYERS = ("raw", "processed", "features", "models")

Month = tuple[int, int]  # (год, месяц)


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
        return [parse_month(value) for value in months]

    def trips_url(self, year: int, month: int) -> str:
        """Адрес месячного файла поездок на сайте TLC."""
        template = self.data["source"]["trips_template"]
        return f"{self.data['source']['base_url']}/{template.format(year=year, month=month)}"

    @property
    def zones_url(self) -> str:
        """Адрес справочника зон на сайте TLC."""
        return f"{self.data['source']['base_url']}/{self.data['source']['zones_path']}"

    # --- Обработка и обучение ---

    @property
    def spark(self) -> dict[str, Any]:
        return self.profile.get("spark", {})

    @property
    def compression(self) -> str:
        return self.data["parquet"]["compression"]

    @property
    def train_end(self) -> Month:
        return parse_month(self.data["split"]["train_end"])

    @property
    def test_start(self) -> Month:
        return parse_month(self.data["split"]["test_start"])

    @property
    def train_sample_fraction(self) -> float:
        return float(self.data["train"]["sample_fraction"])

    @property
    def seed(self) -> int:
        return int(self.data["train"]["seed"])


def load_config(path: str = DEFAULT_CONFIG_PATH, env: str | None = None) -> Config:
    """Читает YAML-конфиг и выбирает профиль запуска.

    Профиль берётся по убыванию приоритета: аргумент env, переменная окружения FARECAST_ENV,
    ключ env в файле конфигурации.
    """
    # Локально подхватываем .env с ключами доступа. Уже заданные переменные не перезаписываются.
    load_dotenv()

    with open(path, encoding="utf-8") as file:
        data = yaml.safe_load(file)

    env = env or os.environ.get(ENV_VARIABLE) or data.get("env", "local")
    profiles = data.get("profiles", {})
    if env not in profiles:
        raise ValueError(f"Профиль {env!r} не найден в {path}, доступны: {', '.join(profiles)}")

    cfg = Config(env=env, data=data)
    if "{bucket}" in str(cfg.profile["root"]) and not cfg.bucket:
        raise ValueError(f"Для профиля {env!r} нужно указать storage.bucket в {path}")
    # Ранняя проверка периода и списка месяцев: ошибка в конфиге видна до запуска Spark.
    month_range(data["period"]["start"], data["period"]["end"])
    cfg.months
    return cfg


def add_common_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Добавляет аргументы, общие для всех скриптов проекта."""
    parser.add_argument("--config", default=DEFAULT_CONFIG_PATH, help="путь к файлу конфигурации")
    parser.add_argument(
        "--env",
        default=None,
        help=f"профиль запуска (local или cluster); по умолчанию — переменная {ENV_VARIABLE}",
    )
    return parser
