"""The prediction API: the int8 ONNX model behind FastAPI, with the metrics the SLOs are built on."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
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
from pydantic import AwareDatetime, BaseModel, Field

from . import onnx_model
from .data import ZONES
from .features import vector

log = logging.getLogger("etaline")

ZoneName = Annotated[str, Field(description="Delivery zone", examples=["Harbour"])]


class Order(BaseModel):
    zone: ZoneName
    distance_km: float = Field(gt=0, le=40)
    prep_minutes: float = Field(ge=0, le=120, description="The restaurant's estimate")
    items: int = Field(ge=1, le=50)
    raining: bool = False
    courier_load: float = Field(ge=0, le=20, description="Active orders per courier in the zone")
    placed_at: AwareDatetime | None = Field(default=None, description="With a time zone; now if left out")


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
        known = {p["zone"]: float(p["zone_avg_minutes_7d"]) for p in profile if p["zone_avg_minutes_7d"]}
        # A zone with no deliveries all week is unusual, not an error: it gets the city's average.
        usual = sum(known.values()) / len(known)
        self.zone_avg = {z: known.get(z, usual) for z in ZONES}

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


EXAMPLE = Order(zone=ZONES[0], distance_km=2, prep_minutes=12, items=2, courier_load=1.5)


class Champion:
    """The model being served, and the switch to a newer one without a restart.

    `root` is a model's folder, or one with a CHAMPION file naming the folder to serve (see
    cycle.py). A new model must load and answer before it takes over; until then, and if it never
    does, the old one goes on.
    """

    def __init__(self, root: Path, fallback: Path | None = None) -> None:
        self.root = root
        try:
            self.current = self._load(self._target())
        except Exception as e:
            # Nothing published yet, or something that can't be loaded: the model in the image.
            if fallback is None:
                raise
            log.warning("starting with the built-in model: %s", e)
            self.current = self._load(fallback)

    def _target(self) -> Path:
        pointer = self.root / "CHAMPION"
        return self.root / pointer.read_text().strip() if pointer.exists() else self.root

    @staticmethod
    def _load(folder: Path) -> Model:
        if not (folder / "model.int8.onnx").exists():
            raise FileNotFoundError(f"no model in {folder}")
        model = Model(folder)
        minutes = model.predict([EXAMPLE])[0].minutes
        if not 5 <= minutes <= 240:
            raise ValueError(f"{folder} predicts {minutes} minutes for an ordinary order")
        return model

    def refresh(self) -> bool:
        """Switches if another champion has been published. True if it did."""
        target = self._target()
        if target == self.current.dir or not (target / "model.int8.onnx").exists():
            return False
        self.current = self._load(target)
        return True


def create_app(
    model_dir: Path | None = None, fallback_dir: Path | None = None, reload_seconds: float | None = None
) -> FastAPI:
    env = os.environ.get
    spare = env("ETALINE_FALLBACK_DIR")
    fallback = fallback_dir or (Path(spare) if spare else None)
    champion = Champion(model_dir or Path(env("ETALINE_MODEL_DIR", "models/current")), fallback)
    every = reload_seconds if reload_seconds is not None else float(env("ETALINE_RELOAD_SECONDS", "60"))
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
    info = Gauge("etaline_model_info", "Model being served", ["version", "run_id"], registry=registry)
    info.labels(champion.current.version, champion.current.run_id).set(1)
    failed_reloads = Counter(
        "etaline_model_reload_failures", "Published models that could not take over", registry=registry
    )

    def refresh() -> None:
        try:
            if champion.refresh():
                info.clear()
                info.labels(champion.current.version, champion.current.run_id).set(1)
                log.info("now serving %s", champion.current.version)
        except Exception:
            failed_reloads.inc()
            log.exception("the new model can't take over; still serving %s", champion.current.version)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        async def watch() -> None:
            while True:
                await asyncio.sleep(every)
                await asyncio.to_thread(refresh)

        task = asyncio.create_task(watch())
        yield
        task.cancel()

    app = FastAPI(
        title="Etaline",
        version="0.1.0",
        description="Delivery-time predictions with an honest range.",
        lifespan=lifespan,
    )

    @app.middleware("http")
    async def measure(request: Request, call_next: Callable[[Request], Awaitable[Response]]) -> Response:
        if request.url.path in ("/metrics", "/healthz"):
            return await call_next(request)
        t0 = time.perf_counter()
        code = "5xx"
        try:
            response = await call_next(request)
            code = f"{response.status_code // 100}xx"
            return response
        finally:
            # The route's own pattern: a label from the address would grow with every made-up one.
            route = getattr(request.scope.get("route"), "path", "other")
            latency.labels(route).observe(time.perf_counter() - t0)
            requests.labels(route, code).inc()

    @app.get("/healthz")
    def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/readyz")
    def readyz() -> dict[str, str]:
        return {"status": "ready", "model_version": champion.current.version}

    @app.get("/zones")
    def zones() -> list[str]:
        return ZONES

    @app.post("/predict")
    async def predict(order: Order) -> Prediction:
        return champion.current.predict([order])[0]

    @app.post("/predict/batch")
    async def predict_batch(batch: Batch) -> list[Prediction]:
        return champion.current.predict(batch.orders) if batch.orders else []

    @app.get("/metrics")
    def metrics() -> Response:
        return Response(generate_latest(registry), media_type=CONTENT_TYPE_LATEST)

    return app
