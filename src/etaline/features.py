"""Turns feature rows into the model's input matrix. Training, serving and the browser demo
(site/src/features.ts) build exactly the same vector, in this order."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd

from .data import ZONES

NUMERIC = [
    "distance_km",
    "prep_minutes",
    "items",
    "raining",
    "courier_load",
    "weekend",
    "zone_avg_minutes_7d",
    "zone_orders_last_hour",
]
FEATURES = [*NUMERIC, "hour_sin", "hour_cos", *[f"zone={z}" for z in ZONES]]
TARGET = "delivered_minutes"


def matrix(rows: pd.DataFrame) -> np.ndarray:
    out = np.zeros((len(rows), len(FEATURES)), dtype=np.float32)
    for i, col in enumerate(NUMERIC):
        out[:, i] = rows[col].astype("float32").to_numpy()
    angle = 2 * np.pi * rows["hour_of_day"].astype("float32").to_numpy() / 24
    out[:, len(NUMERIC)] = np.sin(angle)
    out[:, len(NUMERIC) + 1] = np.cos(angle)
    zone_idx = rows["zone"].map({z: i for i, z in enumerate(ZONES)})
    if zone_idx.isna().any():
        raise ValueError(f"unknown zone: {sorted(set(rows['zone'][zone_idx.isna()]))}")
    out[np.arange(len(rows)), len(NUMERIC) + 2 + zone_idx.astype(int).to_numpy()] = 1.0
    return out


def vector(row: Mapping[str, Any]) -> list[float]:
    """One row, without pandas: what the API does per request."""
    hour = float(row["hour_of_day"])
    angle = 2 * math.pi * hour / 24
    v = [float(row[c]) for c in NUMERIC] + [math.sin(angle), math.cos(angle)]
    if row["zone"] not in ZONES:
        raise ValueError(f"unknown zone: {row['zone']}")
    v += [1.0 if row["zone"] == z else 0.0 for z in ZONES]
    return v
