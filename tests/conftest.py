"""Общие настройки тестов.

Тесты, которым нужна сессия Spark, получают её через фикстуру spark. На Windows они
пропускаются: Spark там не может записывать файлы. Полный набор запускается в контейнере:

    docker compose run --rm spark pytest
"""

import sys

import pytest

from src.common.config import load_config

CONFIG_PATH = "configs/config.yaml"


def pytest_collection_modifyitems(items):
    if sys.platform != "win32":
        return
    skip = pytest.mark.skip(reason="нужен Spark: docker compose run --rm spark pytest")
    for item in items:
        if "spark" in getattr(item, "fixturenames", ()):
            item.add_marker(skip)


@pytest.fixture(scope="session")
def spark():
    """Одна сессия на весь прогон, с теми же настройками, что у шагов пайплайна."""
    from src.common.spark import create_spark

    session = create_spark(load_config(CONFIG_PATH, "local"), "farecast-tests")
    yield session
    session.stop()
