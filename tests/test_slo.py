from __future__ import annotations

from pathlib import Path

import numpy as np

from etaline.slo import Alert, budget_remaining, burn_rate, firing, load, prometheus_rules

SPEC = load(Path(__file__).resolve().parents[1] / "config" / "slo.yaml")
AVAIL = next(s for s in SPEC.slos if s.name == "availability")


def test_budget_and_burn_rate_math() -> None:
    assert round(AVAIL.budget, 6) == 0.005
    assert round(burn_rate(0.005, AVAIL), 9) == 1.0
    assert round(burn_rate(0.072, AVAIL), 6) == 14.4
    good = np.array([9950.0])
    total = np.array([10000.0])
    assert abs(budget_remaining(good, total, AVAIL)) < 1e-9  # exactly at the objective: nothing left


def test_alert_budget_shares_match_the_workbook() -> None:
    page_fast, page_slow, ticket = SPEC.alerts
    assert round(page_fast.budget_share(28), 3) == 0.021
    assert round(page_slow.budget_share(28), 3) == 0.054
    assert round(ticket.budget_share(28), 3) == 0.107


def test_fast_burn_pages_quickly_and_stops_when_fixed() -> None:
    step = 60
    minutes = 6 * 60
    total = np.full(minutes, 1000.0)
    good = total.copy()
    good[120:150] = 0.0  # a 30-minute outage
    fast = Alert("page", 14.4, "1h", "5m")
    f = firing(good, total, AVAIL, fast, step)
    first = int(np.argmax(f))
    assert 120 <= first <= 125  # pages within minutes
    assert not f[160:].any()  # the 5-minute window lets it clear soon after recovery


def test_slow_leak_opens_a_ticket_not_a_page() -> None:
    step = 300
    n = 3 * 24 * 12
    total = np.full(n, 1000.0)
    good = total - 6.0  # 0.6% errors: just over the 0.5% budget
    ticket = Alert("ticket", 1, "3d", "6h")
    fast = Alert("page", 14.4, "1h", "5m")
    assert firing(good, total, AVAIL, ticket, step)[-1]
    assert not firing(good, total, AVAIL, fast, step).any()


def test_prometheus_rules() -> None:
    rules = prometheus_rules(SPEC)
    assert len(rules["groups"]) == 3
    avail = rules["groups"][0]["rules"]
    records = [r for r in avail if "record" in r]
    alerts = [r for r in avail if "alert" in r]
    assert [r["record"].rsplit("_rate", 1)[1] for r in records] == ["5m", "30m", "1h", "6h", "3d"]
    assert len(alerts) == 3
    record = "slo:etaline_api_availability:error_ratio"
    assert alerts[0]["expr"] == f"{record}_rate1h > 0.072 and {record}_rate5m > 0.072"
    assert "[1h]" in records[2]["expr"] and "{w}" not in records[2]["expr"]
    # Built on what failed: with no success at all the ratio is 1, not missing.
    assert 'code="5xx"' in records[0]["expr"] and "or vector(0)" in records[0]["expr"]
    down = rules["groups"][2]["rules"][0]
    assert down["expr"] == "absent(etaline_model_info)" and down["labels"]["severity"] == "page"
