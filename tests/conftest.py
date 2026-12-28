from __future__ import annotations

import os
import warnings
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
warnings.filterwarnings("ignore")

from etaline.data import GenConfig, generate  # noqa: E402
from etaline.warehouse import DuckDBWarehouse  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def orders() -> pd.DataFrame:
    return generate(GenConfig(days=24, orders_per_day=400))


@pytest.fixture(scope="session")
def warehouse(orders: pd.DataFrame) -> DuckDBWarehouse:
    return DuckDBWarehouse(orders)


@pytest.fixture(scope="session")
def trained(tmp_path_factory: pytest.TempPathFactory, warehouse: DuckDBWarehouse) -> dict[str, Any]:
    from etaline.train import TrainConfig, train

    d = tmp_path_factory.mktemp("mlflow")
    uri = f"sqlite:///{d}/mlflow.db"
    res = train(warehouse, TrainConfig(hidden=(64, 32)), uri)
    return {"uri": uri, **res}
