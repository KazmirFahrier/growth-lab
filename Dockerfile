FROM python:3.12.11-slim AS python-base

ENV PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# Builds the data and the models. Holds the truth file, the simulator, dbt and
# MLflow. Nothing but finished files leaves this stage.
FROM python-base AS builder

WORKDIR /build
RUN python -m venv /opt/pipeline
ENV PATH="/opt/pipeline/bin:${PATH}" \
    GROWTH_LAB_TRUTH_PATH=/build/truth.yaml \
    GROWTH_LAB_DBT_DIR=/build/dbt

COPY pyproject.toml constraints.txt README.md truth.yaml ./
COPY src ./src
COPY dbt ./dbt

RUN pip install ".[pipeline]" -c constraints.txt
RUN python -m growth_lab build --db /build/data/growth_lab.duckdb \
    && python -m growth_lab export-mmm --out /build/models/mmm.json

FROM builder AS churn-builder

ENV GROWTH_LAB_MODEL_DIR=/build/churn \
    MLFLOW_TRACKING_URI=sqlite:////build/mlflow.db \
    GIT_PYTHON_REFRESH=quiet
RUN pip install ".[ml]" -c constraints.txt
RUN growth-lab-train --db /build/data/growth_lab.duckdb --no-register

# One Python environment per service with only what that service imports. The
# simulator holds the answers of the scenarios, so it is removed as well.
FROM python-base AS analytics-env

WORKDIR /src
COPY pyproject.toml constraints.txt README.md ./
COPY src ./src
RUN python -m venv /opt/growth-lab \
    && /opt/growth-lab/bin/pip install ".[service]" -c constraints.txt \
    && rm -rf /opt/growth-lab/lib/python3.12/site-packages/growth_lab/simulator \
    && /opt/growth-lab/bin/pip uninstall --yes pip

FROM python-base AS churn-env

WORKDIR /src
COPY pyproject.toml constraints.txt README.md ./
COPY src ./src
RUN python -m venv /opt/growth-lab \
    && /opt/growth-lab/bin/pip install ".[service,churn]" -c constraints.txt \
    && rm -rf /opt/growth-lab/lib/python3.12/site-packages/growth_lab/simulator \
    && /opt/growth-lab/bin/pip uninstall --yes pip

FROM python-base AS runtime-base

ENV PATH="/opt/growth-lab/bin:${PATH}" \
    GROWTH_LAB_ENV=production \
    GROWTH_LAB_MAX_REQUEST_BYTES=1048576 \
    GROWTH_LAB_LOG_LEVEL=INFO

RUN pip uninstall --yes --root-user-action=ignore pip \
    && groupadd --gid 10001 growthlab \
    && useradd --uid 10001 --gid growthlab --no-create-home --shell /usr/sbin/nologin growthlab
WORKDIR /app

FROM runtime-base AS analytics

ENV GROWTH_LAB_DB=/app/data/growth_lab.duckdb \
    GROWTH_LAB_MMM_PARAMS=/app/models/mmm.json
COPY --from=analytics-env /opt/growth-lab /opt/growth-lab
COPY --from=builder --chown=growthlab:growthlab /build/data ./data
COPY --from=builder --chown=growthlab:growthlab /build/models/mmm.json ./models/mmm.json
USER 10001:10001
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --start-period=10s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/healthz', timeout=2)"]
CMD ["uvicorn", "growth_lab.service:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000", "--workers", "2", "--no-access-log"]

# The churn service scores what the caller sends. It gets the model bundle and
# no customer data.
FROM runtime-base AS churn

ENV GROWTH_LAB_CHURN_MODEL=/app/models/churn_model.joblib \
    GROWTH_LAB_FEATURE_NAMES=/app/models/feature_names.json \
    GROWTH_LAB_MODEL_CARD=/app/models/model_card.json
COPY --from=churn-env /opt/growth-lab /opt/growth-lab
COPY --from=churn-builder --chown=growthlab:growthlab /build/churn ./models
USER 10001:10001
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --start-period=10s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/ready', timeout=2)"]
CMD ["uvicorn", "growth_lab.serve.app:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000", "--workers", "2", "--no-access-log"]

FROM analytics AS production
