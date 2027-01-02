"""GCP infrastructure for Etaline, in Pulumi (Python).

- BigQuery: the orders table (partitioned by day, clustered by zone) and the training-features view,
  built from the same sql/features.sql the trainer and tests run.
- Cloud Storage: the MLflow registry, every run's files and the champion the API serves, versioned,
  with old versions expiring.
- Artifact Registry + Cloud Run: the prediction API, scaled to zero when idle. It reads the
  champion from the bucket and picks up a new one without a deploy.
- Cloud Run job + Cloud Scheduler: weekly retraining that registers a challenger, runs the
  gate and publishes the champion.
- Cloud Monitoring: the SLOs from config/slo.yaml and multi-window burn-rate alerts for each,
  and an alert when the retraining job itself fails.
- Three service accounts with only the roles they use.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pulumi
import pulumi_gcp as gcp
import yaml

ROOT = Path(__file__).resolve().parents[1]
APP_UID = "10001"  # the image's user; a mounted bucket belongs to root unless told otherwise
UNITS = {"m": 60, "h": 3600, "d": 86400}


def _seconds(w: str) -> int:
    return int(w[:-1]) * UNITS[w[-1]]


def _bigquery(
    project: str, location: str, labels: dict[str, str], after_apis: pulumi.ResourceOptions
) -> dict[str, Any]:
    ds = gcp.bigquery.Dataset(
        "etaline",
        dataset_id="etaline",
        location=location,
        description="Delivery orders and the features Etaline trains on",
        labels=labels,
        delete_contents_on_destroy=False,
        opts=after_apis,
    )
    schema = [
        {"name": "order_id", "type": "STRING", "mode": "REQUIRED"},
        {"name": "created_at", "type": "TIMESTAMP", "mode": "REQUIRED"},
        {"name": "zone", "type": "STRING", "mode": "REQUIRED"},
        {"name": "distance_km", "type": "FLOAT64", "mode": "REQUIRED"},
        {"name": "prep_minutes", "type": "FLOAT64", "mode": "REQUIRED"},
        {"name": "items", "type": "INT64", "mode": "REQUIRED"},
        {"name": "raining", "type": "BOOL", "mode": "REQUIRED"},
        {"name": "courier_load", "type": "FLOAT64", "mode": "REQUIRED"},
        {
            "name": "delivered_minutes",
            "type": "FLOAT64",
            "mode": "NULLABLE",
            "description": "Filled in when the order is delivered",
        },
    ]
    orders = gcp.bigquery.Table(
        "orders",
        dataset_id=ds.dataset_id,
        table_id="orders",
        schema=json.dumps(schema),
        time_partitioning={"type": "DAY", "field": "created_at", "expiration_ms": 400 * 86400 * 1000},
        clusterings=["zone"],
        require_partition_filter=False,
        labels=labels,
        deletion_protection=True,
    )
    features_sql = (ROOT / "sql" / "features.sql").read_text()
    features = gcp.bigquery.Table(
        "features",
        dataset_id=ds.dataset_id,
        table_id="training_features",
        view=ds.dataset_id.apply(
            lambda d: {"query": features_sql.replace("{dataset}", f"{project}.{d}"), "use_legacy_sql": False}
        ),
        labels=labels,
        deletion_protection=False,
        opts=pulumi.ResourceOptions(depends_on=[orders]),
    )
    return {"dataset": ds, "orders": orders, "features": features}


def _slos(
    service_id: pulumi.Input[str],
    spec: dict[str, Any],
    run_name: pulumi.Input[str],
    channels: list[pulumi.Input[str]],
) -> dict[str, Any]:
    svc = gcp.monitoring.CustomService(
        "api-service", service_id=service_id, display_name="Etaline prediction API"
    )
    base = pulumi.Output.concat(
        'resource.type="cloud_run_revision" AND resource.labels.service_name="', run_name, '"'
    )
    slos: dict[str, gcp.monitoring.Slo] = {}
    alerts: list[gcp.monitoring.AlertPolicy] = []
    for s in spec["slos"]:
        if s.get("threshold_seconds"):
            sli = {
                "distribution_cut": {
                    "distribution_filter": pulumi.Output.concat(
                        'metric.type="run.googleapis.com/request_latencies" AND ', base
                    ),
                    "range": {"min": 0, "max": s["threshold_seconds"] * 1000},
                }
            }
        else:
            sli = {
                "good_total_ratio": {
                    "total_service_filter": pulumi.Output.concat(
                        'metric.type="run.googleapis.com/request_count" AND ', base
                    ),
                    "bad_service_filter": pulumi.Output.concat(
                        'metric.type="run.googleapis.com/request_count" AND ',
                        base,
                        ' AND metric.labels.response_code_class="5xx"',
                    ),
                }
            }
        slo = gcp.monitoring.Slo(
            f"slo-{s['name']}",
            service=svc.service_id,
            slo_id=s["name"],
            display_name=s["description"],
            goal=s["objective"],
            rolling_period_days=spec["window_days"],
            request_based_sli=sli,
        )
        slos[s["name"]] = slo
        for a in spec["alerts"]:

            def cond(
                window: str, slo_name: pulumi.Output[str] = slo.name, rate: float = a["burn_rate"]
            ) -> dict[str, Any]:
                return {
                    "display_name": f"burn rate over {window} > {rate}",
                    "condition_threshold": {
                        "filter": slo_name.apply(
                            lambda n: f'select_slo_burn_rate("{n}", "{_seconds(window)}s")'
                        ),
                        "comparison": "COMPARISON_GT",
                        "threshold_value": rate,
                        "duration": "0s",
                    },
                }

            alerts.append(
                gcp.monitoring.AlertPolicy(
                    f"burn-{s['name']}-{a['long']}",
                    display_name=(
                        f"{spec['service']} {s['name']}: budget burning {a['burn_rate']}x ({a['severity']})"
                    ),
                    combiner="AND",  # both windows: fires fast, and stops fast once fixed
                    conditions=[cond(a["long"]), cond(a["short"])],
                    notification_channels=channels,
                    severity="CRITICAL" if a["severity"] == "page" else "WARNING",
                    user_labels={"severity": a["severity"], "slo": s["name"]},
                    documentation={
                        "content": (
                            f"{s['description']} Objective {s['objective']:.1%} over "
                            f"{spec['window_days']} days. See the runbook in the Etaline README."
                        ),
                        "mime_type": "text/markdown",
                    },
                )
            )
    return {"service": svc, "slos": slos, "alerts": alerts}


def stack() -> dict[str, Any]:
    gcfg = pulumi.Config("gcp")
    cfg = pulumi.Config("etaline")
    project = gcfg.get("project") or "etaline-demo-project"
    region = gcfg.get("region") or "europe-west1"
    bq_location = cfg.get("bigqueryLocation") or "EU"
    public = (cfg.get("public") or "true") == "true"
    labels = {"app": "etaline", "managed-by": "pulumi"}
    spec = yaml.safe_load((ROOT / "config" / "slo.yaml").read_text())

    apis = [
        gcp.projects.Service(f"api-{name.split('.')[0]}", service=name, disable_on_destroy=False)
        for name in (
            "iam.googleapis.com",
            "storage.googleapis.com",
            "run.googleapis.com",
            "artifactregistry.googleapis.com",
            "bigquery.googleapis.com",
            "monitoring.googleapis.com",
            "cloudscheduler.googleapis.com",
        )
    ]
    after_apis = pulumi.ResourceOptions(depends_on=apis)

    bq = _bigquery(project, bq_location, labels, after_apis)

    artifacts = gcp.storage.Bucket(
        "mlflow-artifacts",
        location=region.upper(),
        uniform_bucket_level_access=True,
        public_access_prevention="enforced",
        versioning={"enabled": True},
        lifecycle_rules=[{"action": {"type": "Delete"}, "condition": {"days_since_noncurrent_time": 30}}],
        labels=labels,
    )
    registry = gcp.artifactregistry.Repository(
        "images",
        repository_id="etaline",
        location=region,
        format="DOCKER",
        cleanup_policies=[
            {"id": "keep-recent", "action": "KEEP", "most_recent_versions": {"keep_count": 10}}
        ],
        labels=labels,
        opts=after_apis,
    )

    api_sa = gcp.serviceaccount.Account(
        "api-sa", account_id="etaline-api", display_name="Etaline API", opts=after_apis
    )
    trainer_sa = gcp.serviceaccount.Account(
        "trainer-sa", account_id="etaline-trainer", display_name="Etaline trainer", opts=after_apis
    )
    # The API may read the champion's bucket, and has no project roles at all.
    gcp.storage.BucketIAMMember(
        "api-reads-champion",
        bucket=artifacts.name,
        role="roles/storage.objectViewer",
        member=api_sa.email.apply(lambda e: f"serviceAccount:{e}"),
    )
    # The trainer reads features, writes runs and artifacts, and nothing else.
    gcp.bigquery.DatasetIamMember(
        "trainer-reads-features",
        dataset_id=bq["dataset"].dataset_id,
        role="roles/bigquery.dataViewer",
        member=trainer_sa.email.apply(lambda e: f"serviceAccount:{e}"),
    )
    gcp.projects.IAMMember(
        "trainer-runs-queries",
        project=project,
        role="roles/bigquery.jobUser",
        member=trainer_sa.email.apply(lambda e: f"serviceAccount:{e}"),
    )
    gcp.storage.BucketIAMMember(
        "trainer-writes-artifacts",
        bucket=artifacts.name,
        role="roles/storage.objectAdmin",
        member=trainer_sa.email.apply(lambda e: f"serviceAccount:{e}"),
    )

    image = cfg.get("image") or pulumi.Output.concat(
        region, "-docker.pkg.dev/", project, "/etaline/api:latest"
    )
    api = gcp.cloudrunv2.Service(
        "api",
        name="etaline-api",
        location=region,
        ingress="INGRESS_TRAFFIC_ALL",
        deletion_protection=False,
        labels=labels,
        template={
            "service_account": api_sa.email,
            "scaling": {"min_instance_count": 0, "max_instance_count": 3},  # free tier friendly
            "max_instance_request_concurrency": 40,
            "execution_environment": "EXECUTION_ENVIRONMENT_GEN2",  # what mounting a bucket needs
            "volumes": [{"name": "state", "gcs": {"bucket": artifacts.name, "read_only": True}}],
            "containers": [
                {
                    "image": image,
                    "ports": {"container_port": 8080},
                    "volume_mounts": [{"name": "state", "mount_path": "/state"}],
                    # Until the first retraining has published one, the champion built into the image.
                    "envs": [
                        {"name": "ETALINE_MODEL_DIR", "value": "/state/models"},
                        {"name": "ETALINE_FALLBACK_DIR", "value": "/model"},
                    ],
                    "resources": {"limits": {"cpu": "1", "memory": "512Mi"}, "cpu_idle": True},
                    "startup_probe": {
                        "http_get": {"path": "/readyz"},
                        "period_seconds": 2,
                        "failure_threshold": 15,
                    },
                    "liveness_probe": {"http_get": {"path": "/healthz"}, "period_seconds": 15},
                }
            ],
        },
        opts=pulumi.ResourceOptions(depends_on=[*apis, registry]),
    )
    if public:
        gcp.cloudrunv2.ServiceIamMember(
            "api-public", name=api.name, location=region, role="roles/run.invoker", member="allUsers"
        )

    trainer = gcp.cloudrunv2.Job(
        "trainer",
        name="etaline-train",
        location=region,
        deletion_protection=False,
        labels=labels,
        template={
            "template": {
                "service_account": trainer_sa.email,
                "max_retries": 1,
                "execution_environment": "EXECUTION_ENVIRONMENT_GEN2",
                "timeout": "1800s",
                "volumes": [
                    {
                        "name": "state",
                        "gcs": {
                            "bucket": artifacts.name,
                            "mount_options": [f"uid={APP_UID}", f"gid={APP_UID}"],
                        },
                    }
                ],
                "containers": [
                    {
                        "image": image,
                        "commands": ["etaline"],
                        "args": [
                            "cycle",
                            "--bigquery",
                            pulumi.Output.concat(project, ".", bq["dataset"].dataset_id),
                            "--state",
                            "/state",
                        ],
                        "volume_mounts": [{"name": "state", "mount_path": "/state"}],
                        "resources": {"limits": {"cpu": "2", "memory": "2Gi"}},
                    }
                ],
            }
        },
        opts=after_apis,
    )
    scheduler_sa = gcp.serviceaccount.Account("scheduler-sa", account_id="etaline-scheduler", opts=after_apis)
    gcp.cloudrunv2.JobIamMember(
        "scheduler-runs-trainer",
        name=trainer.name,
        location=region,
        role="roles/run.invoker",
        member=scheduler_sa.email.apply(lambda e: f"serviceAccount:{e}"),
    )
    gcp.cloudscheduler.Job(
        "weekly-retrain",
        region=region,
        schedule="0 3 * * 1",
        time_zone="Etc/UTC",
        description="Retrain on the latest orders; the gate decides whether it ships",
        http_target={
            "http_method": "POST",
            "uri": trainer.name.apply(
                lambda n: (
                    f"https://{region}-run.googleapis.com/apis/run.googleapis.com/v1/namespaces/{project}/jobs/{n}:run"
                )
            ),
            "oauth_token": {"service_account_email": scheduler_sa.email},
        },
        opts=after_apis,
    )

    channels: list[pulumi.Input[str]] = []
    if email := cfg.get("alertEmail"):
        ch = gcp.monitoring.NotificationChannel(
            "oncall", type="email", labels={"email_address": email}, display_name="Etaline on-call"
        )
        channels.append(ch.name)
    # A retraining that stops working is silent otherwise: the API goes on with last month's model.
    gcp.monitoring.AlertPolicy(
        "retrain-failed",
        display_name="etaline-train: the weekly retraining failed",
        combiner="OR",
        conditions=[
            {
                "display_name": "a failed execution",
                "condition_threshold": {
                    "filter": pulumi.Output.concat(
                        'metric.type="run.googleapis.com/job/completed_execution_count"',
                        ' AND resource.type="cloud_run_job" AND resource.labels.job_name="',
                        trainer.name,
                        '" AND metric.labels.result="failed"',
                    ),
                    "comparison": "COMPARISON_GT",
                    "threshold_value": 0,
                    "duration": "0s",
                    "aggregations": [{"alignment_period": "3600s", "per_series_aligner": "ALIGN_SUM"}],
                },
            }
        ],
        notification_channels=channels,
        severity="WARNING",
        user_labels={"severity": "ticket"},
        opts=after_apis,
    )
    mon = _slos("etaline-api", spec, api.name, channels)

    pulumi.export("api_url", api.uri)
    pulumi.export("features_view", bq["features"].table_id)
    pulumi.export("artifacts_bucket", artifacts.url)
    pulumi.export("slos", list(mon["slos"].keys()))
    return {
        "bq": bq,
        "artifacts": artifacts,
        "registry": registry,
        "api": api,
        "trainer": trainer,
        "api_sa": api_sa,
        "trainer_sa": trainer_sa,
        **mon,
    }
