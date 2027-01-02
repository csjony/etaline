from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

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


def test_zone_features_match_what_was_known_at_the_door(orders: pd.DataFrame) -> None:
    """The window functions against the same rule written out the slow way, order by order."""
    some = orders.copy()
    # A few on the road for hours (placed long ago, not delivered yet) and a few never delivered.
    some.loc[some.index[::97], "delivered_minutes"] = 300.0
    some.loc[some.index[::101], "delivered_minutes"] = np.nan
    got = DuckDBWarehouse(some).query("features").set_index("order_id")
    assert len(got) == some["delivered_minutes"].notna().sum()

    placed = some["created_at"].astype("int64") / pd.Timedelta("1s").value
    done = placed + np.ceil(some["delivered_minutes"] * 60)
    for i in some[some["delivered_minutes"].notna()].sample(150, random_state=4).index:
        here = some["zone"] == some.at[i, "zone"]
        now = placed[i]
        known = some.loc[here & (done < now) & (done >= now - 7 * 86400), "delivered_minutes"]
        row = got.loc[some.at[i, "order_id"]]
        if known.empty:
            assert pd.isna(row["zone_avg_minutes_7d"])
        else:
            assert row["zone_avg_minutes_7d"] == pytest.approx(known.mean())
        assert row["zone_orders_last_hour"] == (here & (placed < now) & (placed >= now - 3600)).sum()


def test_usual_orders_agree_with_what_the_model_trained_on(warehouse: DuckDBWarehouse) -> None:
    # Serving looks up an hour's usual count where training counted; on average they must be the same.
    f = warehouse.query("features")
    last = f[f["created_at"] > f["created_at"].max() - pd.Timedelta("7d")]
    p = warehouse.query("zone_profile").set_index(["zone", "hour"])["orders_per_hour"]
    usual = p.loc[list(zip(last["zone"], last["created_at"].dt.hour, strict=True))]
    assert usual.mean() == pytest.approx(last["zone_orders_last_hour"].mean(), rel=0.1)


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
