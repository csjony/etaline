"""Where features come from: BigQuery in production, DuckDB on a laptop and in CI.

The SQL in ``sql/`` is written once, in BigQuery's dialect. ``DuckDBWarehouse`` transpiles it with
sqlglot and runs it on a local copy of the orders table, so tests exercise the exact queries
production runs.
"""

from __future__ import annotations

from importlib import resources
from pathlib import Path
from typing import Protocol

import duckdb
import pandas as pd
import sqlglot


def load_sql(name: str) -> str:
    local = Path(__file__).resolve().parents[2] / "sql" / f"{name}.sql"
    if local.exists():
        return local.read_text()
    return resources.files("etaline").joinpath("sql", f"{name}.sql").read_text()


class Warehouse(Protocol):
    def query(self, name: str) -> pd.DataFrame: ...


class DuckDBWarehouse:
    """Runs the BigQuery SQL locally against an ``orders`` DataFrame or a Parquet file."""

    def __init__(self, orders: pd.DataFrame | str | Path, dataset: str = "etaline") -> None:
        self.dataset = dataset
        self.con = duckdb.connect()
        self.con.execute(f"create schema {dataset}")
        if isinstance(orders, pd.DataFrame):
            self.con.register("orders_df", orders)
            self.con.execute(f"create table {dataset}.orders as select * from orders_df")
        else:
            self.con.execute(f"create table {dataset}.orders as select * from read_parquet(?)", [str(orders)])

    def to_duckdb(self, name: str) -> str:
        sql = load_sql(name).replace("{dataset}", self.dataset)
        return sqlglot.transpile(sql, read="bigquery", write="duckdb", pretty=True)[0]

    def query(self, name: str) -> pd.DataFrame:
        df: pd.DataFrame = self.con.execute(self.to_duckdb(name)).df()
        return df


class BigQueryWarehouse:  # pragma: no cover - needs a GCP project
    """Runs the same SQL on BigQuery. Install with ``pip install etaline[gcp]``."""

    def __init__(self, project: str, dataset: str, location: str = "EU") -> None:
        from google.cloud import bigquery

        self.client = bigquery.Client(project=project, location=location)
        self.dataset = f"{project}.{dataset}"

    def query(self, name: str) -> pd.DataFrame:
        sql = load_sql(name).replace("{dataset}", self.dataset)
        df: pd.DataFrame = self.client.query(sql).result().to_dataframe()
        return df
