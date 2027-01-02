"""Two weeks of the retraining job, each with an empty disk and only the shared folder kept."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from etaline.cycle import cycle
from etaline.serve import create_app
from etaline.train import TrainConfig
from etaline.warehouse import DuckDBWarehouse

GATE = Path(__file__).resolve().parents[1] / "config" / "gate.yaml"
ORDER = {"zone": "Harbour", "distance_km": 2.4, "prep_minutes": 12, "items": 2, "courier_load": 1.5}


@pytest.fixture(scope="module")
def weeks(warehouse: DuckDBWarehouse, tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    state = tmp_path_factory.mktemp("bucket")
    first = cycle(warehouse, state, GATE, TrainConfig(hidden=(64, 32)))
    second = cycle(warehouse, state, GATE, TrainConfig(hidden=(64, 32), max_iter=6))
    return {"state": state, "first": first, "second": second}


def test_the_second_week_knows_the_first(weeks: dict[str, Any]) -> None:
    assert weeks["first"]["gate"]["passed"] and weeks["first"]["serving"] == "v1"
    gate = weeks["second"]["gate"]
    assert gate["champion_before"] == 1 and weeks["second"]["version"] == 2
    against = next(c for c in gate["checks"] if c["name"] == "no regression vs champion")
    assert not against["ok"] and against["value"] > 2  # a six-epoch model is clearly worse


def test_a_blocked_model_is_not_published(weeks: dict[str, Any]) -> None:
    models = weeks["state"] / "models"
    assert weeks["second"]["serving"] == "v1"
    assert (models / "CHAMPION").read_text() == "v1"
    assert [p.name for p in models.iterdir() if p.is_dir()] == ["v1"]


@pytest.fixture
def shelf(weeks: dict[str, Any], tmp_path: Path) -> Path:
    shutil.copytree(weeks["state"] / "models", tmp_path / "models")
    return tmp_path / "models"


def publish(shelf: Path, name: str, version: str) -> Path:
    shutil.copytree(shelf / "v1", shelf / name)
    (shelf / name / "VERSION").write_text(version)
    (shelf / "CHAMPION").write_text(name)
    return shelf / name


def version(c: TestClient) -> str:
    return str(c.post("/predict", json=ORDER).json()["model_version"])


def eventually(c: TestClient, want: str) -> None:
    import time

    for _ in range(100):
        if version(c) == want:
            return
        time.sleep(0.05)
    raise AssertionError(f"still {version(c)}, wanted {want}")


def test_the_api_switches_to_a_new_champion_by_itself(shelf: Path) -> None:
    with TestClient(create_app(shelf, reload_seconds=0.05)) as c:
        assert version(c) == "etaline-eta/1"
        publish(shelf, "v5", "etaline-eta/5")
        eventually(c, "etaline-eta/5")
        info = [
            line for line in c.get("/metrics").text.splitlines() if line.startswith("etaline_model_info{")
        ]
        assert len(info) == 1 and "etaline-eta/5" in info[0]


def test_a_damaged_model_never_takes_over(shelf: Path) -> None:
    with TestClient(create_app(shelf, reload_seconds=0.05)) as c:
        broken = publish(shelf, "v6", "etaline-eta/6")
        (broken / "model.int8.onnx").write_bytes(b"not a model")
        import time

        time.sleep(0.4)
        assert version(c) == "etaline-eta/1"
        text = c.get("/metrics").text
        failures = next(x for x in text.splitlines() if x.startswith("etaline_model_reload_failures_total "))
        assert float(failures.split()[1]) >= 1
        publish(shelf, "v7", "etaline-eta/7")
        eventually(c, "etaline-eta/7")


def test_before_the_first_week_the_image_has_a_model(weeks: dict[str, Any], tmp_path: Path) -> None:
    empty = tmp_path / "models"
    with TestClient(create_app(empty, weeks["state"] / "models" / "v1", reload_seconds=60)) as c:
        assert version(c) == "etaline-eta/1"
    with pytest.raises(FileNotFoundError):
        create_app(empty)


def test_an_instance_starting_next_to_a_damaged_model_still_answers(shelf: Path) -> None:
    (publish(shelf, "v6", "etaline-eta/6") / "model.int8.onnx").write_bytes(b"not a model")
    with TestClient(create_app(shelf, shelf / "v1", reload_seconds=60)) as c:
        assert version(c) == "etaline-eta/1"


def test_a_zone_without_deliveries_still_gets_an_answer(shelf: Path) -> None:
    path = shelf / "v1" / "zone_profile.json"
    path.write_text(json.dumps([r for r in json.loads(path.read_text()) if r["zone"] != "Harbour"]))
    with TestClient(create_app(shelf)) as c:
        assert 10 < c.post("/predict", json=ORDER).json()["minutes"] < 60
