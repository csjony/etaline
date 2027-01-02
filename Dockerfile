# The prediction API and the weekly trainer, one image. The build runs the pipeline once (made-up data,
# train, quantize, gate) so there is always a champion to serve. On GCP both mount the same bucket:
# the trainer publishes each new champion there, and the API switches to it.
FROM python:3.12-slim AS base
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 MLFLOW_DISABLE_TELEMETRY=true
COPY requirements.lock ./
RUN pip install --no-cache-dir --require-hashes -r requirements.lock
COPY pyproject.toml README.md ./
COPY src src
COPY sql sql
COPY config config
RUN pip install --no-cache-dir --no-deps .

FROM base AS build
RUN etaline generate && etaline train && etaline promote && etaline pull --out /model

FROM base
ENV ETALINE_MODEL_DIR=/model HOME=/tmp
RUN useradd -r -u 10001 app
COPY --from=build /model /model
USER app
EXPOSE 8080
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8080/healthz')"
CMD ["etaline", "serve", "--port", "8080"]
