# Окружение для локальных прогонов Spark: Python 3.8, Java 17, зависимости из uv.lock.
# Нужен, потому что Spark на Windows без winutils не умеет записывать файлы.
FROM python:3.8-slim-bookworm AS spark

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

# Локальный Airflow (сервис airflow в compose.yaml): тот же Spark и код проекта, сам Airflow —
# в отдельном окружении /opt/airflow-venv, чтобы его зависимости не смешивались с проектными.
# Версия 2.10 — последняя, что работает на Python 3.8. Провайдер Yandex нужен, чтобы в том же
# интерфейсе разбирался и DAG для облака (dags/farecast_pipeline.py); запускать его здесь нельзя.
FROM spark AS airflow

ARG AIRFLOW_VERSION=2.10.5
ADD https://raw.githubusercontent.com/apache/airflow/constraints-${AIRFLOW_VERSION}/constraints-3.8.txt /tmp/airflow-constraints.txt
RUN uv venv /opt/airflow-venv --python /usr/local/bin/python3.8 \
    && uv pip install --python /opt/airflow-venv/bin/python \
        --constraint /tmp/airflow-constraints.txt \
        "apache-airflow==${AIRFLOW_VERSION}" apache-airflow-providers-yandex pytest

# Команда airflow берётся из своего окружения, а python в задачах — из окружения проекта.
ENV PATH=/opt/venv/bin:/opt/airflow-venv/bin:$PATH \
    AIRFLOW_HOME=/opt/airflow

CMD ["airflow", "standalone"]
