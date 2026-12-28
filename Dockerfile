# The prediction API. The build runs the pipeline once (made-up data, train, quantize, gate) so the
# image always ships a champion that passed the gate. On GCP the weekly trainer job registers
# models in MLflow instead, and the image is built with `etaline pull` from that registry.
FROM python:3.12-slim AS build
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src src
COPY sql sql
COPY config config
RUN pip install --no-cache-dir .
RUN etaline generate && etaline train && etaline promote && etaline pull --out /model

FROM python:3.12-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 ETALINE_MODEL_DIR=/model
COPY pyproject.toml README.md ./
COPY src src
COPY sql sql
RUN pip install --no-cache-dir . && useradd -r app
COPY --from=build /model /model
COPY config config
USER app
EXPOSE 8080
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8080/healthz')"
CMD ["etaline", "serve", "--model-dir", "/model", "--port", "8080"]
