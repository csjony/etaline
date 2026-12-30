<div align="center">

# Etaline

**Delivery-time predictions you can ship: features in BigQuery, every model tracked and gated in MLflow, an int8-quantized ONNX model served behind SLOs, and the GCP infrastructure in Pulumi.**

<p><a href="https://csjony.github.io/etaline/"><img alt="Open the demo" src="https://img.shields.io/badge/Open%20the%20demo-drag%20the%20pins-17211c?style=for-the-badge"></a></p>

<p><a href="https://github.com/csjony/etaline/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/csjony/etaline/actions/workflows/ci.yml/badge.svg"></a>
<a href="https://github.com/csjony/etaline/actions/workflows/pages.yml"><img alt="Demo site build" src="https://github.com/csjony/etaline/actions/workflows/pages.yml/badge.svg"></a><br>
<img alt="Python" src="https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white">
<img alt="MLflow" src="https://img.shields.io/badge/MLflow-0194E2?style=flat-square&logo=mlflow&logoColor=white">
<img alt="ONNX Runtime" src="https://img.shields.io/badge/ONNX%20Runtime-int8-005CED?style=flat-square&logo=onnx&logoColor=white">
<img alt="BigQuery" src="https://img.shields.io/badge/BigQuery-669DF6?style=flat-square&logo=googlebigquery&logoColor=white">
<img alt="Pulumi" src="https://img.shields.io/badge/Pulumi-8A3391?style=flat-square&logo=pulumi&logoColor=white">
<img alt="Google Cloud" src="https://img.shields.io/badge/Google%20Cloud-4285F4?style=flat-square&logo=googlecloud&logoColor=white">
<img alt="FastAPI" src="https://img.shields.io/badge/FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white">
<img alt="Prometheus" src="https://img.shields.io/badge/Prometheus-SLOs-E6522C?style=flat-square&logo=prometheus&logoColor=white">
<img alt="Docker" src="https://img.shields.io/badge/Docker-2496ED?style=flat-square&logo=docker&logoColor=white">
<img alt="license MIT" src="https://img.shields.io/badge/license%20MIT-64748b?style=flat-square"></p>

</div>

> Portfolio project, built with AI-assisted engineering. The city, its zones and every order are made up.

![Etaline demo: a city map with a kitchen and a door to drag, the predicted minutes changing with distance and rain, the model registry with a blocked version, quantization and the Pulumi stack](docs/walkthrough.gif)

"Your order arrives in 25 to 32 minutes" is a promise. Getting it right is the easy half; the hard half is shipping a new model every week without ever making that promise worse, and knowing within minutes when the service behind it stops keeping it. Etaline is that whole loop for a made-up delivery company: point-in-time features in BigQuery, a model tracked and versioned in MLflow, a promotion gate that blocks a worse or badly quantized model, an int8 ONNX model served by FastAPI, SLOs with multi-window burn-rate alerts, and all of it on GCP in one Pulumi program.

The [demo](https://csjony.github.io/etaline/) is a map: drag the kitchen or the door, make it rain, and the current champion, the real int8 ONNX file from the pipeline, answers in your browser with onnxruntime-web and says what would get the order there sooner. The other tabs show the MLflow registry with a challenger the gate blocked, a quantization benchmark you can run, a week of simulated traffic through the SLO alerts, and the stack Pulumi defines.

## For reviewers

**What it shows, in 30 seconds**

- **Features written once, in BigQuery SQL.** [`sql/features.sql`](sql/features.sql) is point-in-time correct (each order only sees deliveries finished before it was placed), the trainer runs it on BigQuery, the tests run the same file on DuckDB through sqlglot, and Pulumi creates it as a BigQuery view. A test poisons future data and checks no past feature moves.
- **MLflow as the system of record.** Every training run logs parameters, metrics, the ONNX files and the zone profile; the model is registered with a `challenger` alias, and only the gate moves `champion`, which is what serving pulls.
- **A promotion gate, not a vibe check.** [`config/gate.yaml`](config/gate.yaml): absolute bars (error, beating the rule of thumb, honest ranges), a no-regression check against the champion, and a limit on what int8 quantization may cost. The demo's registry shows v3 blocked for being about 12% worse.
- **Quantization measured, not assumed.** Export to ONNX with standard ops, dynamic int8 quantization, then size, accuracy and latency compared on held-out data. The README says plainly where int8 doesn't help (single requests on a model this small).
- **SLOs from one file.** [`config/slo.yaml`](config/slo.yaml) generates Prometheus recording and alert rules (checked by `promtool` in CI), the Cloud Monitoring SLOs and burn-rate policies in Pulumi, and the load test's pass/fail bar. The alert maths is unit tested: a 30-minute outage pages within minutes and clears soon after; a slow leak opens a ticket, not a page.
- **Infrastructure as reviewed code.** [`infra/etaline_infra.py`](infra/etaline_infra.py): BigQuery (partitioned, clustered), a private versioned artifacts bucket, Artifact Registry, Cloud Run scaled to zero, a weekly retraining job on Cloud Scheduler, monitoring, and service accounts with only the roles they use. Tested with Pulumi's mocks.

**Code worth reading**

| File | Why |
| --- | --- |
| [`sql/features.sql`](sql/features.sql) | Point-in-time window features in BigQuery SQL |
| [`src/etaline/warehouse.py`](src/etaline/warehouse.py) | One SQL file, two engines: BigQuery in production, DuckDB via sqlglot locally |
| [`src/etaline/train.py`](src/etaline/train.py) | Time-based split, MLflow tracking and registry, ONNX export and int8 quantization |
| [`src/etaline/promote.py`](src/etaline/promote.py) | The gate that decides which version is the champion |
| [`src/etaline/serve.py`](src/etaline/serve.py) | FastAPI serving with honest ranges and the SLI metrics |
| [`src/etaline/slo.py`](src/etaline/slo.py) | Error budgets, burn rates and generated Prometheus rules |
| [`infra/etaline_infra.py`](infra/etaline_infra.py) | The GCP stack in Pulumi, including Cloud Monitoring SLOs and alert policies |

**Tests:** 30 in all. 21 Python tests cover the features SQL (including the leakage test), training, the gate (promote, then block a regression and a badly quantized model), the API and its metrics, and the SLO maths; 7 run the Pulumi program with mocks; 2 check that the browser builds the same feature vectors and gets the same predictions as Python. CI also runs the pipeline end to end, serves the champion and load-tests it against the SLOs, builds the Docker image, and validates the generated rules with `promtool`.

## How it fits together

```mermaid
flowchart LR
  BQ[("BigQuery<br/>orders + features view")] -->|sql/features.sql| T["Trainer<br/>Cloud Run job, weekly"]
  T -->|runs, metrics, ONNX files| ML[("MLflow<br/>tracking + registry on GCS")]
  T --> G{"Promotion gate<br/>config/gate.yaml"}
  G -->|moves the champion alias| ML
  ML -->|etaline pull champion| API["Prediction API<br/>FastAPI + int8 ONNX on Cloud Run"]
  API -->|requests, latency histogram| MON["Prometheus / Cloud Monitoring<br/>SLOs + burn-rate alerts"]
  SLO["config/slo.yaml"] --> MON
  P["Pulumi program"] -.-> BQ & T & ML & API & MON
```

## Numbers from the pipeline

On the most recent 15% of 42,000 made-up orders, which the model never trained on:

| | |
| --- | --- |
| Mean error | 1.87 minutes, against 6.24 for "the zone's 7-day average" |
| Within 5 minutes | 95% of orders |
| Range shown (p10 to p90 of validation errors) | holds 77% of orders, aiming for 80% |
| int8 vs fp32 | 7.4 KB vs 14.5 KB, accuracy unchanged (−0.2%) |
| API under load in CI | p99 well under 100 ms, 0 failures (see the demo's SLO tab for the latest run) |

## Run it

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"
pytest -q                      # 28 Python tests, including the Pulumi program with mocks

etaline generate               # made-up orders -> data/orders.parquet
etaline train                  # features (BigQuery SQL on DuckDB), train, quantize, register a challenger
etaline promote                # run the gate; moves the champion alias only if it passes
etaline pull                   # champion's ONNX files -> models/current
etaline serve                  # API on :8080, docs at /docs, metrics at /metrics
etaline loadtest               # holds the running API to the SLOs
etaline slo rules              # Prometheus recording and burn-rate alert rules
mlflow ui --backend-store-uri sqlite:///mlflow.db   # browse runs and versions

# Against BigQuery instead of the local copy (needs a GCP project and pip install -e ".[gcp]")
etaline train --bigquery my-project.etaline

# Infrastructure
cd infra && pulumi preview     # after `pulumi login` and setting gcp:project
```

## Runbook (what the alerts mean)

- **Availability page (14.4x over 1 hour, or 6x over 6 hours).** The API is returning 5xx. Check the latest Cloud Run revision; if it started with a deploy, roll back to the previous revision. The model can't cause 5xx for valid input, so look at the container and its startup probe first.
- **Latency page.** More than 1% of predictions are slower than 100 ms at a rate that spends the budget in hours. Check instance count against `max_instance_count`, cold starts after scaling from zero, and noisy neighbours. The model itself takes microseconds, so latency is almost always the platform.
- **Ticket (1x over 3 days).** A slow leak: the month's budget will be gone before the month is. Fix it in working hours.

## Limits, honestly

- The data is generated, so the model's job is easier than real life. The structure is realistic (peaks, rain, zone friction, courier load, a long right tail), and the pipeline treats it like real data.
- The Pulumi program is tested with mocks and not deployed to a live project, to keep this portfolio free to run.
- Serving uses the zone profile shipped with the model for the two zone features. In production those would come from a low-latency feature store refreshed from BigQuery.

## Licence

MIT
