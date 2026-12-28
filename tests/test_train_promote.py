from __future__ import annotations

from pathlib import Path
from typing import Any

import mlflow
import yaml
from mlflow.tracking import MlflowClient

from etaline.promote import checks, promote
from etaline.train import MODEL_NAME, split_by_time

ROOT = Path(__file__).resolve().parents[1]


def test_split_is_by_time(warehouse: Any) -> None:
    f = warehouse.query("features")
    tr, va, te = split_by_time(f, 0.15, 0.15)
    assert tr["created_at"].max() <= va["created_at"].min() <= te["created_at"].min()


def test_model_beats_the_rule_of_thumb(trained: dict[str, Any]) -> None:
    m = trained["metrics"]
    assert m["test_mae"] < 0.5 * m["baseline_test_mae"]
    assert abs(m["test_bias"]) < 1.0


def test_int8_is_half_the_size_and_as_accurate(trained: dict[str, Any]) -> None:
    m = trained["metrics"]
    assert m["int8_size_kb"] < 0.65 * m["fp32_size_kb"]
    assert m["int8_mae_increase_pct"] < 3


def test_run_is_tracked_and_registered(trained: dict[str, Any]) -> None:
    mlflow.set_tracking_uri(trained["uri"])
    client = MlflowClient(trained["uri"], trained["uri"])
    mv = client.get_model_version_by_alias(MODEL_NAME, "challenger")
    assert mv.run_id == trained["run_id"]
    run = client.get_run(mv.run_id)
    assert run.data.params["hidden"] == "64x32"
    files = {f.path for f in client.list_artifacts(mv.run_id, "model")}
    assert {"model/model.onnx", "model/model.int8.onnx", "model/zone_profile.json"} <= files


def test_gate_promotes_then_blocks_a_regression(trained: dict[str, Any], tmp_path: Path) -> None:
    gate = ROOT / "config" / "gate.yaml"
    first = promote(trained["uri"], gate)
    assert first["passed"] and first["promoted"]

    champ = trained["metrics"]
    worse = {**champ, "test_mae": champ["test_mae"] * 1.10}
    result = checks(worse, champ, yaml.safe_load(gate.read_text()))
    failed = [c.name for c in result if not c.ok]
    assert failed == ["no regression vs champion"]


def test_gate_fails_a_model_that_quantizes_badly(trained: dict[str, Any]) -> None:
    gate = yaml.safe_load((ROOT / "config" / "gate.yaml").read_text())
    bad = {**trained["metrics"], "int8_mae_increase_pct": 9.0}
    assert [c.name for c in checks(bad, None, gate) if not c.ok] == ["int8 accuracy cost"]
