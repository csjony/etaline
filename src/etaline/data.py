"""Made-up delivery orders for a made-up city, with a known structure the model has to learn.

The generator is deterministic for a seed, so tests, CI and the demo all see the same data.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

ZONES = [
    "Old Town",
    "Harbour",
    "Riverside",
    "University",
    "Northfield",
    "Airport Park",
    "Hillcrest",
    "Docklands",
]
# Minutes a courier typically loses in each zone (parking, stairs, gated blocks).
ZONE_FRICTION = np.array([4.0, 2.5, 1.5, 3.0, 1.0, 0.5, 2.0, 3.5])
# Average distance from restaurants to customers in each zone, km.
ZONE_DISTANCE = np.array([1.6, 2.4, 3.1, 2.0, 4.5, 6.0, 3.6, 2.8])


@dataclass(frozen=True)
class GenConfig:
    days: int = 60
    orders_per_day: int = 700
    seed: int = 7
    start: str = "2026-09-01"


def generate(cfg: GenConfig = GenConfig()) -> pd.DataFrame:
    rng = np.random.default_rng(cfg.seed)
    n = cfg.days * cfg.orders_per_day
    day = rng.integers(0, cfg.days, n)
    # Lunch and dinner peaks.
    hour = np.where(rng.random(n) < 0.42, rng.normal(12.8, 1.2, n), rng.normal(19.6, 1.6, n))
    hour = np.clip(hour, 10.0, 23.5)
    created = pd.to_datetime(cfg.start) + pd.to_timedelta(day, "D") + pd.to_timedelta(hour * 3600, "s")
    zone = rng.integers(0, len(ZONES), n)
    distance = np.clip(rng.gamma(4.0, ZONE_DISTANCE[zone] / 4.0), 0.3, 14.0)
    prep = np.clip(rng.gamma(6.0, 2.2, n), 4.0, 45.0)
    items = 1 + rng.poisson(1.4, n)
    weekday = created.dayofweek.to_numpy()  # Monday = 0
    # Rain comes in spells that last most of a day.
    rainy_days = rng.random(cfg.days) < 0.22
    rain = rainy_days[day] & (rng.random(n) < 0.85)
    peak = ((hour > 12) & (hour < 13.75)) | ((hour > 18.5) & (hour < 21))
    load = np.clip(rng.normal(1.6 + 1.3 * peak + 0.8 * rain + 0.4 * (weekday >= 4), 0.5, n), 0.5, 6.0)

    ride = distance * (2.6 + 0.9 * rain) * (1 + 0.18 * peak)
    wait_for_courier = 2.0 + 2.2 * np.maximum(load - 1.5, 0) ** 1.3
    minutes = (
        np.maximum(prep, wait_for_courier + 3)
        + ride
        + ZONE_FRICTION[zone]
        + 0.6 * items
        + rng.gamma(2.0, 1.6, n)  # long right tail: real deliveries run late, rarely early
    )
    df = pd.DataFrame(
        {
            "order_id": [f"o{i:07d}" for i in range(n)],
            "created_at": created,
            "zone": np.array(ZONES)[zone],
            "distance_km": distance.round(2),
            "prep_minutes": prep.round(1),
            "items": items,
            "raining": rain,
            "courier_load": load.round(2),
            "delivered_minutes": minutes.round(1),
        }
    )
    return df.sort_values("created_at", kind="stable").reset_index(drop=True)
