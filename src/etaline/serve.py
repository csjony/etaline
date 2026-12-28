"""The prediction API: the int8 ONNX model behind FastAPI, with the metrics the SLOs are built on."""

from __future__ import annotations

import json
import os
import time
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Annotated

import numpy as np
from fastapi import FastAPI, HTTPException, Request, Response
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)
from pydantic import BaseModel, Field

from . import onnx_model
from .data import ZONES
from .features import vector

ZoneName = Annotated[str, Field(description="Delivery zone", examples=["Harbour"])]


class Order(BaseModel):
    zone: ZoneName
    distance_km: float = Field(gt=0, le=40)
    prep_minutes: float = Field(ge=0, le=120, description="The restaurant's estimate")
    items: int = Field(ge=1, le=50)
    raining: bool = False
    courier_load: float = Field(ge=0, le=20, description="Active orders per courier in the zone")
    placed_at: datetime | None = None


class Prediction(BaseModel):
    minutes: float
    range_minutes: tuple[float, float]
    eta: datetime
    eta_range: tuple[datetime, datetime]
    model_version: str


class Batch(BaseModel):
    orders: list[Order] = Field(max_length=500)


class Model:
    def __init__(self, model_dir: Path) -> None:
        self.dir = model_dir
        self.sess = onnx_model.session(model_dir / "model.int8.onnx")
        meta = self.sess.get_modelmeta().custom_metadata_map
        self.interval = tuple(json.loads(meta["interval"]))
        self.run_id = meta.get("run_id", "")
        self.version = (
            (model_dir / "VERSION").read_text().strip() if (model_dir / "VERSION").exists() else "dev"
        )
        profile = json.loads((model_dir / "zone_profile.json").read_text())
        self.profile = {(p["zone"], int(p["hour"])): p for p in profile}
        self.zone_avg = {p["zone"]: p["zone_avg_minutes_7d"] for p in profile}

    def rows(self, orders: list[Order]) -> tuple[np.ndarray, list[datetime]]:
        xs, times = [], []
        for o in orders:
            if o.zone not in ZONES:
                raise HTTPException(422, f"unknown zone {o.zone!r}; known zones: {', '.join(ZONES)}")
            t = (o.placed_at or datetime.now(UTC)).astimezone(UTC)
            p = self.profile.get((o.zone, t.hour))
            xs.append(
                vector(
                    {
                        **o.model_dump(),
                        "raining": float(o.raining),
                        "weekend": float(t.weekday() >= 5),
                        "hour_of_day": t.hour + t.minute / 60,
                        "zone_avg_minutes_7d": self.zone_avg[o.zone],
                        "zone_orders_last_hour": p["orders_per_hour"] if p else 0.0,
                    }
                )
            )
            times.append(t)
        return np.asarray(xs, dtype=np.float32), times

    def predict(self, orders: list[Order]) -> list[Prediction]:
        x, times = self.rows(orders)
        mins = onnx_model.predict(self.sess, x)
        lo, hi = self.interval
        out = []
        for m, t in zip(mins, times, strict=True):
            m = max(float(m), 5.0)
            low, high = max(m + lo, 3.0), m + hi
            out.append(
                Prediction(
                    minutes=round(m, 1),
                    range_minutes=(round(low), round(high)),
                    eta=t + timedelta(minutes=m),
                    eta_range=(t + timedelta(minutes=low), t + timedelta(minutes=high)),
                    model_version=self.version,
                )
            )
        return out


def create_app(model_dir: Path | None = None) -> FastAPI:
    model = Model(model_dir or Path(os.environ.get("ETALINE_MODEL_DIR", "models/current")))
    registry = CollectorRegistry()
    # The two SLIs: requests that didn't fail, and requests answered within the latency threshold.
    requests = Counter(
        "etaline_requests", "Requests by route and status class", ["route", "code"], registry=registry
    )
    latency = Histogram(
        "etaline_request_duration_seconds",
        "Request latency",
        ["route"],
        registry=registry,
        buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5),
    )
    Gauge("etaline_model_info", "Model being served", ["version", "run_id"], registry=registry).labels(
        model.version, model.run_id
    ).set(1)

    app = FastAPI(
        title="Etaline", version="0.1.0", description="Delivery-time predictions with an honest range."
    )

    @app.middleware("http")
    async def measure(request: Request, call_next: Callable[[Request], Awaitable[Response]]) -> Response:
        route = request.url.path
        if route in ("/metrics", "/healthz"):
            return await call_next(request)
        t0 = time.perf_counter()
        code = "5xx"
        try:
            response = await call_next(request)
            code = f"{response.status_code // 100}xx"
            return response
        finally:
            latency.labels(route).observe(time.perf_counter() - t0)
            requests.labels(route, code).inc()

    @app.get("/healthz")
    def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/readyz")
    def readyz() -> dict[str, str]:
        return {"status": "ready", "model_version": model.version}

    @app.get("/zones")
    def zones() -> list[str]:
        return ZONES

    @app.post("/predict")
    async def predict(order: Order) -> Prediction:
        return model.predict([order])[0]

    @app.post("/predict/batch")
    async def predict_batch(batch: Batch) -> list[Prediction]:
        return model.predict(batch.orders) if batch.orders else []

    @app.get("/metrics")
    def metrics() -> Response:
        return Response(generate_latest(registry), media_type=CONTENT_TYPE_LATEST)

    return app
