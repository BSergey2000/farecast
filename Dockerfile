# Окружение для локальных прогонов Spark: Python 3.11, Java 17, зависимости из uv.lock.
# Нужен, потому что Spark на Windows без winutils не умеет записывать файлы.
FROM python:3.11-slim-bookworm

RUN apt-get update \
    && apt-get install -y --no-install-recommends openjdk-17-jre-headless procps \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.13.1 /uv /bin/uv

# Виртуальное окружение лежит вне /app: папка проекта монтируется с хоста
# и не должна смешиваться с .venv, созданным в Windows.
ENV UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_LINK_MODE=copy \
    PATH=/opt/venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen

CMD ["python", "-m", "src.common.spark"]
