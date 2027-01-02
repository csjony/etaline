"""SLO tooling: error budgets, burn rates, and the Prometheus rules generated from config/slo.yaml."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

UNITS = {"m": 60, "h": 3600, "d": 86400}


def seconds(window: str) -> int:
    return int(window[:-1]) * UNITS[window[-1]]


@dataclass(frozen=True)
class Alert:
    severity: str
    burn_rate: float
    long: str
    short: str

    def budget_share(self, window_days: int) -> float:
        """Share of the whole window's error budget spent if this burn lasts the long window."""
        return self.burn_rate * seconds(self.long) / (window_days * 86400)


@dataclass(frozen=True)
class SLO:
    name: str
    objective: float
    total: str
    good: str = ""  # one of the two: what went right, or what went wrong
    bad: str = ""
    description: str = ""
    threshold_seconds: float | None = None

    @property
    def budget(self) -> float:
        return 1 - self.objective


@dataclass(frozen=True)
class Spec:
    service: str
    window_days: int
    slos: list[SLO]
    alerts: list[Alert]
    alive: str = ""

    def error_ratio(self, slo: SLO, window: str) -> str:
        total = slo.total.replace("{w}", window)
        if slo.bad:
            return f"({slo.bad.replace('{w}', window)} or vector(0)) / ({total})"
        return f"1 - ({slo.good.replace('{w}', window)}) / ({total})"


def load(path: Path) -> Spec:
    raw = yaml.safe_load(path.read_text())
    return Spec(
        service=raw["service"],
        window_days=int(raw["window_days"]),
        slos=[SLO(**s) for s in raw["slos"]],
        alerts=[Alert(**a) for a in raw["alerts"]],
        alive=raw.get("alive", ""),
    )


def burn_rate(error_ratio: float, slo: SLO) -> float:
    """How fast the budget is going: 1.0 spends exactly the budget over the SLO window."""
    return error_ratio / slo.budget


def budget_remaining(good: np.ndarray, total: np.ndarray, slo: SLO) -> float:
    """Share of the error budget left after these events (can go negative)."""
    t = float(np.sum(total))
    if t == 0:
        return 1.0
    bad = t - float(np.sum(good))
    return 1 - bad / (slo.budget * t)


def firing(good: np.ndarray, total: np.ndarray, slo: SLO, alert: Alert, step_s: int) -> np.ndarray:
    """For a time series of per-step good/total counts, whether the alert fires at each step."""

    def ratio(window: str) -> np.ndarray:
        n = max(1, seconds(window) // step_s)
        k = np.ones(n)
        tot = np.convolve(total, k)[: len(total)]
        bad = np.convolve(total - good, k)[: len(total)]
        out: np.ndarray = np.divide(bad, tot, out=np.zeros_like(bad, dtype=float), where=tot > 0)
        return out

    thr = alert.burn_rate * slo.budget
    result: np.ndarray = (ratio(alert.long) > thr) & (ratio(alert.short) > thr)
    return result


def prometheus_rules(spec: Spec) -> dict[str, Any]:
    windows = sorted({w for a in spec.alerts for w in (a.long, a.short)}, key=seconds)
    groups = []
    for s in spec.slos:
        record = f"slo:{spec.service.replace('-', '_')}_{s.name}:error_ratio"
        rules: list[dict[str, Any]] = [
            {
                "record": f"{record}_rate{w}",
                "expr": spec.error_ratio(s, w),
                "labels": {"service": spec.service, "slo": s.name},
            }
            for w in windows
        ]
        for a in spec.alerts:
            thr = round(a.burn_rate * s.budget, 6)
            rules.append(
                {
                    "alert": f"{spec.service}-{s.name}-burn-{a.long}",
                    "expr": f"{record}_rate{a.long} > {thr} and {record}_rate{a.short} > {thr}",
                    "for": "2m" if a.severity == "page" else "15m",
                    "labels": {"severity": a.severity, "service": spec.service, "slo": s.name},
                    "annotations": {
                        "summary": f"{spec.service} {s.name}: error budget burning {a.burn_rate}x too fast",
                        "description": (
                            f"Over {a.long} (and still over the last {a.short}) the {s.name} SLO "
                            f"({s.objective:.1%}) is burning at more than {a.burn_rate}x. At this pace "
                            f"{a.budget_share(spec.window_days):.0%} of the {spec.window_days}-day budget "
                            f"is gone in {a.long}."
                        ),
                    },
                }
            )
        groups.append({"name": f"slo-{spec.service}-{s.name}", "rules": rules})
    if spec.alive:
        down = {
            "alert": f"{spec.service}-down",
            "expr": f"absent({spec.alive})",
            "for": "5m",
            "labels": {"severity": "page", "service": spec.service},
            "annotations": {"summary": f"{spec.service}: no instance has reported for five minutes"},
        }
        groups.append({"name": f"alive-{spec.service}", "rules": [down]})
    return {"groups": groups}
