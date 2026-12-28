"""Unit tests for the Pulumi program, with Pulumi's mocks: no cloud account, no provider plugins."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pulumi
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "infra"))


class Mocks(pulumi.runtime.Mocks):
    def new_resource(self, args: pulumi.runtime.MockResourceArgs) -> tuple[str, dict[str, Any]]:
        out = dict(args.inputs)
        if args.typ == "gcp:serviceaccount/account:Account":
            out["email"] = f"{args.inputs['accountId']}@demo.iam.gserviceaccount.com"
        if args.typ == "gcp:monitoring/slo:Slo":
            out["name"] = f"projects/demo/services/etaline-api/serviceLevelObjectives/{args.inputs['sloId']}"
        if args.typ == "gcp:cloudrunv2/service:Service":
            out["uri"] = "https://etaline-api-abc.a.run.app"
        if args.typ == "gcp:storage/bucket:Bucket":
            out["name"] = f"{args.name}-1234"
            out["url"] = f"gs://{args.name}-1234"
        return f"{args.name}-id", out

    def call(self, args: pulumi.runtime.MockCallArgs) -> tuple[dict[str, Any], list[tuple[str, str]] | None]:
        return {}, None


pulumi.runtime.set_mocks(Mocks(), preview=False)

import etaline_infra  # noqa: E402

RES = etaline_infra.stack()
SPEC = yaml.safe_load((ROOT / "config" / "slo.yaml").read_text())


def resolve(output: pulumi.Output[Any]) -> Any:
    box: dict[str, Any] = {}

    def keep(v: Any) -> None:
        box["v"] = v

    output.apply(keep)
    return box


@pulumi.runtime.test
def test_api_scales_to_zero_and_probes_the_model() -> pulumi.Output[Any]:
    def check(t: dict[str, Any]) -> None:
        assert t["scaling"]["min_instance_count"] == 0
        c = t["containers"][0]
        assert c["startup_probe"]["http_get"]["path"] == "/readyz"
        assert c["resources"]["limits"]["memory"] == "512Mi"
        assert t["service_account"].startswith("etaline-api@")

    return RES["api"].template.apply(check)


@pulumi.runtime.test
def test_artifacts_bucket_is_private_and_versioned() -> pulumi.Output[Any]:
    b = RES["artifacts"]

    def check(args: list[Any]) -> None:
        uniform, pap, versioning = args
        assert uniform is True
        assert pap == "enforced"
        assert versioning["enabled"] is True

    return pulumi.Output.all(b.uniform_bucket_level_access, b.public_access_prevention, b.versioning).apply(
        check
    )


@pulumi.runtime.test
def test_features_view_runs_the_same_sql_as_training() -> pulumi.Output[Any]:
    sql = (ROOT / "sql" / "features.sql").read_text()

    def check(view: dict[str, Any]) -> None:
        assert view["use_legacy_sql"] is False
        assert "zone_avg_minutes_7d" in view["query"]
        assert view["query"] == sql.replace("{dataset}", "etaline-demo-project.etaline")

    return RES["bq"]["features"].view.apply(check)


@pulumi.runtime.test
def test_orders_partitioned_and_clustered() -> pulumi.Output[Any]:
    t = RES["bq"]["orders"]

    def check(args: list[Any]) -> None:
        part, clus = args
        assert part["field"] == "created_at" and part["type"] == "DAY"
        assert clus == ["zone"]

    return pulumi.Output.all(t.time_partitioning, t.clusterings).apply(check)


@pulumi.runtime.test
def test_slos_match_the_spec() -> pulumi.Output[Any]:
    slos = RES["slos"]
    assert set(slos) == {s["name"] for s in SPEC["slos"]}

    def check(args: list[Any]) -> None:
        avail_goal, lat_goal, lat_sli, days = args
        assert avail_goal == 0.995 and lat_goal == 0.99 and days == 28
        assert lat_sli["distribution_cut"]["range"]["max"] == 100

    return pulumi.Output.all(
        slos["availability"].goal,
        slos["latency"].goal,
        slos["latency"].request_based_sli,
        slos["latency"].rolling_period_days,
    ).apply(check)


@pulumi.runtime.test
def test_every_slo_has_multiwindow_burn_rate_alerts() -> pulumi.Output[Any]:
    alerts = RES["alerts"]
    assert len(alerts) == len(SPEC["slos"]) * len(SPEC["alerts"])

    def check(args: list[Any]) -> None:
        combiner, conditions = args
        assert combiner == "AND"
        assert len(conditions) == 2
        filters = [c["condition_threshold"]["filter"] for c in conditions]
        assert filters[0].startswith('select_slo_burn_rate("projects/demo/services/etaline-api/')
        assert filters[0].endswith('"3600s")') and filters[1].endswith('"300s")')
        assert conditions[0]["condition_threshold"]["threshold_value"] == 14.4

    return pulumi.Output.all(alerts[0].combiner, alerts[0].conditions).apply(check)


def test_api_service_account_has_no_project_roles() -> None:
    # Only the trainer gets project or data roles; checked from the program's own source.
    src = (ROOT / "infra" / "etaline_infra.py").read_text()
    assert "api_sa.email.apply" not in src


if __name__ == "__main__":  # pragma: no cover
    pytest.main([__file__])
