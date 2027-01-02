from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import mlflow
import pytest
from fastapi.testclient import TestClient
from mlflow.tracking import MlflowClient

from etaline.serve import create_app
from etaline.train import MODEL_NAME


@pytest.fixture(scope="module")
def client(trained: dict[str, Any], tmp_path_factory: pytest.TempPathFactory) -> TestClient:
    mlflow.set_tracking_uri(trained["uri"])
    mv = MlflowClient(trained["uri"], trained["uri"]).get_model_version_by_alias(MODEL_NAME, "challenger")
    src = Path(
        mlflow.artifacts.download_artifacts(
            run_id=mv.run_id, artifact_path="model", tracking_uri=trained["uri"]
        )
    )
    dst = tmp_path_factory.mktemp("model") / "current"
    shutil.copytree(src, dst)
    (dst / "VERSION").write_text(f"{MODEL_NAME}/{mv.version}")
    return TestClient(create_app(dst))


ORDER = {
    "zone": "Harbour",
    "distance_km": 2.4,
    "prep_minutes": 12,
    "items": 2,
    "raining": False,
    "courier_load": 1.5,
    "placed_at": "2026-11-03T19:30:00Z",
}


def test_predicts_minutes_with_a_range(client: TestClient) -> None:
    r = client.post("/predict", json=ORDER)
    assert r.status_code == 200
    p = r.json()
    lo, hi = p["range_minutes"]
    assert 10 < p["minutes"] < 60
    assert lo < p["minutes"] < hi
    assert p["model_version"].startswith("etaline-eta/")
    assert p["eta"].startswith("2026-11-03T")


def test_rain_and_distance_push_the_estimate_up(client: TestClient) -> None:
    base = client.post("/predict", json=ORDER).json()["minutes"]
    rain = client.post("/predict", json={**ORDER, "raining": True}).json()["minutes"]
    far = client.post("/predict", json={**ORDER, "distance_km": 7.5}).json()["minutes"]
    assert rain > base and far > base + 5


def test_rejects_bad_input(client: TestClient) -> None:
    assert client.post("/predict", json={**ORDER, "zone": "Atlantis"}).status_code == 422
    assert client.post("/predict", json={**ORDER, "distance_km": -1}).status_code == 422


def test_a_time_without_a_zone_is_refused(client: TestClient) -> None:
    # 19:30 where? The dinner rush moves with the answer.
    assert client.post("/predict", json={**ORDER, "placed_at": "2026-11-03T19:30:00"}).status_code == 422
    a = client.post("/predict", json=ORDER).json()
    b = client.post("/predict", json={**ORDER, "placed_at": "2026-11-04T01:30:00+06:00"}).json()
    assert a["minutes"] == b["minutes"]


def test_made_up_addresses_add_one_series(client: TestClient) -> None:
    for i in range(20):
        client.get(f"/wp-admin/{i}")
    text = client.get("/metrics").text
    assert "wp-admin" not in text
    assert 'etaline_requests_total{code="4xx",route="other"}' in text


def test_batch(client: TestClient) -> None:
    r = client.post("/predict/batch", json={"orders": [ORDER, {**ORDER, "zone": "Airport Park"}]})
    assert r.status_code == 200 and len(r.json()) == 2


def test_an_order_gets_the_same_answer_alone_and_in_a_batch(client: TestClient) -> None:
    far = {**ORDER, "distance_km": 30, "prep_minutes": 90, "items": 40, "raining": True, "courier_load": 9}
    alone = client.post("/predict", json=ORDER).json()
    together = client.post("/predict/batch", json={"orders": [far, ORDER, far]}).json()
    assert together[1] == alone


def test_metrics_feed_the_slis(client: TestClient) -> None:
    client.post("/predict", json=ORDER)
    text = client.get("/metrics").text
    assert 'etaline_requests_total{code="2xx",route="/predict"}' in text
    assert 'etaline_requests_total{code="4xx",route="/predict"}' in text
    assert 'etaline_request_duration_seconds_bucket{le="0.1",route="/predict"}' in text
    assert "etaline_model_info{" in text
