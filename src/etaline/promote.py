"""The promotion gate: compare the challenger with the champion and the fixed bars in
config/gate.yaml, then move the ``champion`` alias only if every check passes."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mlflow
import yaml
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient

from .train import MODEL_NAME


@dataclass
class Check:
    name: str
    value: float
    limit: float
    ok: bool
    detail: str


def checks(ch: dict[str, float], champ: dict[str, float] | None, gate: dict[str, Any]) -> list[Check]:
    a, r = gate["absolute"], gate["relative"]
    beat = 100 * (1 - ch["test_mae"] / ch["baseline_test_mae"])
    out = [
        Check(
            "test MAE",
            ch["test_mae"],
            a["test_mae_max"],
            ch["test_mae"] <= a["test_mae_max"],
            "minutes, on the most recent 15% of orders",
        ),
        Check(
            "beats zone-average baseline",
            beat,
            a["beats_baseline_by_pct"],
            beat >= a["beats_baseline_by_pct"],
            "% lower error than the rule of thumb",
        ),
        Check(
            "int8 accuracy cost",
            ch["int8_mae_increase_pct"],
            a["int8_mae_increase_pct_max"],
            ch["int8_mae_increase_pct"] <= a["int8_mae_increase_pct_max"],
            "% MAE increase from quantizing",
        ),
        Check(
            "int8 p99 latency",
            ch["int8_p99_ms"],
            a["int8_p99_ms_max"],
            ch["int8_p99_ms"] <= a["int8_p99_ms_max"],
            "ms of model time per request",
        ),
        Check(
            "interval coverage",
            ch["test_interval_coverage"],
            a["interval_coverage_min"],
            ch["test_interval_coverage"] >= a["interval_coverage_min"],
            "share of orders inside the range shown",
        ),
    ]
    if champ is not None:
        # Both as they are served (int8), and on the same orders when training measured the champion too.
        before = ch.get("champion_int8_mae", champ["int8_mae"])
        worse = 100 * (ch["int8_mae"] / before - 1)
        out.append(
            Check(
                "no regression vs champion",
                worse,
                r["test_mae_max_regression_pct"],
                worse <= r["test_mae_max_regression_pct"],
                f"% vs champion MAE {before:.3f} on the same orders",
            )
        )
    return out


def _metrics(client: MlflowClient, alias: str) -> tuple[Any, dict[str, float], dict[str, str]] | None:
    try:
        mv = client.get_model_version_by_alias(MODEL_NAME, alias)
    except MlflowException:
        return None
    run = client.get_run(str(mv.run_id))
    return mv, dict(run.data.metrics), dict(run.data.tags)


def promote(tracking_uri: str, gate_path: Path, dry_run: bool = False) -> dict[str, Any]:
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_registry_uri(tracking_uri)
    client = MlflowClient()
    got = _metrics(client, "challenger")
    if got is None:
        raise SystemExit("no challenger registered; run `etaline train` first")
    ch_mv, ch, tags = got
    champ = _metrics(client, "champion")
    if champ is None or tags.get("compared_with_version") != str(champ[0].version):
        ch.pop("champion_int8_mae", None)  # measured against a champion that has since been replaced
    gate = yaml.safe_load(gate_path.read_text())
    result = checks(ch, champ[1] if champ else None, gate)
    passed = all(c.ok for c in result)
    if champ is not None and champ[0].version == ch_mv.version:
        passed = True  # already the champion
    if passed and not dry_run:
        client.set_registered_model_alias(MODEL_NAME, "champion", ch_mv.version)
        client.set_model_version_tag(MODEL_NAME, ch_mv.version, "gate", "passed")
    elif not passed and not dry_run:
        client.set_model_version_tag(MODEL_NAME, ch_mv.version, "gate", "failed")
    return {
        "challenger": int(ch_mv.version),
        "champion_before": int(champ[0].version) if champ else None,
        "promoted": passed and not dry_run,
        "passed": passed,
        "checks": [c.__dict__ for c in result],
    }


def markdown(report: dict[str, Any]) -> str:
    lines = [
        f"### Promotion gate: {'passed' if report['passed'] else 'FAILED'} (version {report['challenger']})",
        "",
        "| Check | Value | Limit | |",
        "| --- | ---: | ---: | --- |",
    ]
    for c in report["checks"]:
        lines.append(f"| {c['name']} | {c['value']:.3f} | {c['limit']} | {'pass' if c['ok'] else 'FAIL'} |")
    return "\n".join(lines) + "\n"
