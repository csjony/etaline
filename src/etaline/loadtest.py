"""A small load test that checks the running API against the SLOs: failures and slow requests
must stay inside the objectives."""

from __future__ import annotations

import asyncio
import random
import time
from dataclasses import dataclass

import httpx
import numpy as np

from .data import ZONES
from .slo import Spec


@dataclass
class Result:
    requests: int
    failures: int
    p50_ms: float
    p95_ms: float
    p99_ms: float
    within_threshold: float
    rps: float


async def run(url: str, n: int = 2000, concurrency: int = 8, threshold_s: float = 0.1) -> Result:
    rng = random.Random(1)
    lat: list[float] = []
    failures = 0
    sem = asyncio.Semaphore(concurrency)

    async with httpx.AsyncClient(base_url=url, timeout=5) as client:

        async def one() -> None:
            nonlocal failures
            body = {
                "zone": rng.choice(ZONES),
                "distance_km": round(rng.uniform(0.5, 9), 2),
                "prep_minutes": round(rng.uniform(5, 30), 1),
                "items": rng.randint(1, 5),
                "raining": rng.random() < 0.2,
                "courier_load": round(rng.uniform(0.8, 4), 2),
            }
            async with sem:
                t0 = time.perf_counter()
                try:
                    r = await client.post("/predict", json=body)
                    if r.status_code != 200:  # every request is valid, so a 4xx is a failure too
                        failures += 1
                except httpx.HTTPError:
                    failures += 1
                lat.append(time.perf_counter() - t0)

        t0 = time.perf_counter()
        await asyncio.gather(*(one() for _ in range(n)))
        took = time.perf_counter() - t0
    a = np.array(lat)
    q = np.percentile(a * 1000, [50, 95, 99])
    return Result(
        n, failures, float(q[0]), float(q[1]), float(q[2]), float(np.mean(a <= threshold_s)), n / took
    )


def verdict(res: Result, spec: Spec) -> list[tuple[str, bool, str]]:
    out = []
    for s in spec.slos:
        if s.threshold_seconds is not None:
            ok = res.within_threshold >= s.objective
            out.append(
                (
                    s.name,
                    ok,
                    f"{res.within_threshold:.2%} within {s.threshold_seconds * 1000:.0f} ms "
                    f"(objective {s.objective:.1%})",
                )
            )
        else:
            good = 1 - res.failures / res.requests
            out.append((s.name, good >= s.objective, f"{good:.2%} succeeded (objective {s.objective:.1%})"))
    return out
