from __future__ import annotations

import numpy as np
import pandas as pd

from etaline.features import FEATURES, matrix, vector
from etaline.warehouse import DuckDBWarehouse


def test_bigquery_sql_transpiles_to_duckdb(warehouse: DuckDBWarehouse) -> None:
    sql = warehouse.to_duckdb("features")
    assert "UNIX_SECONDS" not in sql and "EPOCH" in sql
    assert "`" not in sql


def test_zone_average_only_looks_at_the_past(orders: pd.DataFrame) -> None:
    # Make every order after a cut-off absurdly slow. Features before the cut-off must not move.
    cut = orders["created_at"].quantile(0.6)
    poisoned = orders.copy()
    poisoned.loc[poisoned["created_at"] > cut, "delivered_minutes"] = 999.0
    a = DuckDBWarehouse(orders).query("features").set_index("order_id")
    b = DuckDBWarehouse(poisoned).query("features").set_index("order_id")
    before = a.index[a["created_at"] <= cut]
    pd.testing.assert_series_equal(a.loc[before, "zone_avg_minutes_7d"], b.loc[before, "zone_avg_minutes_7d"])
    # ...and even just after the cut-off, the hour's gap keeps fresh deliveries out.
    soon = a.index[(a["created_at"] > cut) & (a["created_at"] <= cut + pd.Timedelta("1h"))]
    assert (b.loc[soon, "zone_avg_minutes_7d"] < 100).all()


def test_busy_count_includes_the_current_order(warehouse: DuckDBWarehouse) -> None:
    f = warehouse.query("features")
    assert f["zone_orders_last_hour"].min() >= 1


def test_zone_profile_covers_every_zone(warehouse: DuckDBWarehouse) -> None:
    p = warehouse.query("zone_profile")
    assert p["zone"].nunique() == 8
    assert p["orders_per_hour"].gt(0).all()


def test_matrix_and_single_vector_agree(warehouse: DuckDBWarehouse) -> None:
    f = warehouse.query("features").dropna().head(50)
    m = matrix(f)
    assert m.shape == (50, len(FEATURES))
    for i, (_, row) in enumerate(f.iterrows()):
        np.testing.assert_allclose(
            m[i], np.asarray(vector(row.to_dict()), dtype=np.float32), rtol=1e-5, atol=1e-5
        )
    assert (m[:, -8:].sum(axis=1) == 1).all()
