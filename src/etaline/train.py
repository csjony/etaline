"""Train a delivery-time model, track it in MLflow, export it to ONNX, quantize it, register it."""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import pandas as pd
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from . import onnx_model
from .features import FEATURES, TARGET, matrix
from .warehouse import Warehouse

os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

MODEL_NAME = "etaline-eta"
EXPERIMENT = "etaline"


@dataclass
class TrainConfig:
    hidden: tuple[int, ...] = (64, 32)
    alpha: float = 1e-3
    learning_rate: float = 2e-3
    max_iter: int = 300
    seed: int = 7
    val_share: float = 0.15
    test_share: float = 0.15
    tags: dict[str, str] = field(default_factory=dict)


def split_by_time(
    df: pd.DataFrame, val: float, test: float
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Train on the past, validate and test on what came after. A random split would leak:
    orders minutes apart in the same zone share conditions the model shouldn't get to peek at."""
    df = df.sort_values("created_at", kind="stable").reset_index(drop=True)
    a = int(len(df) * (1 - val - test))
    b = int(len(df) * (1 - test))
    return df.iloc[:a], df.iloc[a:b], df.iloc[b:]


def metrics(y: np.ndarray, pred: np.ndarray, prefix: str) -> dict[str, float]:
    err = pred - y
    return {
        f"{prefix}_mae": float(np.mean(np.abs(err))),
        f"{prefix}_p90_abs_error": float(np.percentile(np.abs(err), 90)),
        f"{prefix}_bias": float(np.mean(err)),
        f"{prefix}_within_5min": float(np.mean(np.abs(err) <= 5)),
    }


def champion_on(
    client: MlflowClient, x: np.ndarray, y: np.ndarray, tracking_uri: str
) -> tuple[str, float] | None:
    """The champion's version and its error on these orders. Its own test score is from other, older
    weeks, which may simply have been easier; on the same orders the two can be compared."""
    try:
        mv = client.get_model_version_by_alias(MODEL_NAME, "champion")
    except MlflowException:
        return None
    path = mlflow.artifacts.download_artifacts(
        run_id=mv.run_id, artifact_path="model/model.int8.onnx", tracking_uri=tracking_uri
    )
    sess = onnx_model.session(Path(path))
    if json.loads(sess.get_modelmeta().custom_metadata_map["features"]) != FEATURES:
        return None  # built for other inputs
    return str(mv.version), float(np.mean(np.abs(onnx_model.predict(sess, x) - y)))


def train(
    wh: Warehouse, cfg: TrainConfig, tracking_uri: str, artifact_root: Path | None = None
) -> dict[str, Any]:
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_registry_uri(tracking_uri)
    client = MlflowClient(tracking_uri, tracking_uri)
    if artifact_root is not None and client.get_experiment_by_name(EXPERIMENT) is None:
        client.create_experiment(EXPERIMENT, artifact_location=artifact_root.resolve().as_uri())
    mlflow.set_experiment(EXPERIMENT)

    feats = wh.query("features").dropna(subset=["zone_avg_minutes_7d"])
    profile = wh.query("zone_profile")
    tr, va, te = split_by_time(feats, cfg.val_share, cfg.test_share)
    x_tr, x_va, x_te = matrix(tr), matrix(va), matrix(te)
    y_tr, y_va, y_te = (d[TARGET].to_numpy(np.float32) for d in (tr, va, te))

    pipe = Pipeline(
        [
            ("scale", StandardScaler()),
            (
                "mlp",
                MLPRegressor(
                    hidden_layer_sizes=cfg.hidden,
                    alpha=cfg.alpha,
                    learning_rate_init=cfg.learning_rate,
                    max_iter=cfg.max_iter,
                    early_stopping=True,
                    n_iter_no_change=15,
                    random_state=cfg.seed,
                ),
            ),
        ]
    )

    with mlflow.start_run(tags={"model": MODEL_NAME, **cfg.tags}) as run:
        mlflow.log_params(
            {
                "hidden": "x".join(map(str, cfg.hidden)),
                "alpha": cfg.alpha,
                "learning_rate": cfg.learning_rate,
                "seed": cfg.seed,
                "features": len(FEATURES),
                "rows_train": len(tr),
                "rows_val": len(va),
                "rows_test": len(te),
                "train_until": str(tr["created_at"].max()),
            }
        )
        pipe.fit(x_tr, y_tr)
        pred_va = pipe.predict(x_va).astype(np.float32)
        m: dict[str, float] = {}
        m |= metrics(y_va, pred_va, "val")
        m |= metrics(y_te, pipe.predict(x_te).astype(np.float32), "test")
        # The bar to beat: "it'll take as long as this zone usually takes".
        m |= {"baseline_test_mae": float(np.mean(np.abs(te["zone_avg_minutes_7d"].to_numpy() - y_te)))}
        # A range customers can trust: residual quantiles from validation, applied at serving time.
        resid = y_va - pred_va
        lo, hi = (float(v) for v in np.percentile(resid, [10, 90]))
        m |= {"interval_p10": lo, "interval_p90": hi}
        cover = np.mean((y_te >= pipe.predict(x_te) + lo) & (y_te <= pipe.predict(x_te) + hi))
        m["test_interval_coverage"] = float(cover)

        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            meta = {
                "features": json.dumps(FEATURES),
                "interval": json.dumps([lo, hi]),
                "run_id": run.info.run_id,
            }
            fp32 = onnx_model.export(pipe, len(FEATURES), d / "model.onnx", meta)
            int8 = onnx_model.quantize(fp32, d / "model.int8.onnx")
            b32 = onnx_model.bench(fp32, x_te, y_te)
            b8 = onnx_model.bench(int8, x_te, y_te)
            m |= {f"fp32_{k}": v for k, v in b32.to_dict().items()}
            m |= {f"int8_{k}": v for k, v in b8.to_dict().items()}
            m["int8_mae_increase_pct"] = 100 * (b8.mae - b32.mae) / b32.mae
            if champion := champion_on(client, x_te, y_te, tracking_uri):
                mlflow.set_tag("compared_with_version", champion[0])
                m["champion_int8_mae"] = champion[1]
            profile.to_json(d / "zone_profile.json", orient="records", indent=1)
            (d / "features.json").write_text(json.dumps(FEATURES, indent=1))
            mlflow.log_artifacts(str(d), artifact_path="model")
        mlflow.log_metrics(m)
        mlflow.sklearn.log_model(
            pipe,
            name="sklearn",
            input_example=x_va[:2],
            skops_trusted_types=["sklearn.neural_network._stochastic_optimizers.AdamOptimizer"],
        )

        client.create_registered_model(MODEL_NAME) if not client.search_registered_models(
            f"name='{MODEL_NAME}'"
        ) else None
        mv = client.create_model_version(MODEL_NAME, f"{run.info.artifact_uri}/model", run.info.run_id)
        client.set_registered_model_alias(MODEL_NAME, "challenger", mv.version)
        return {"run_id": run.info.run_id, "version": int(mv.version), "metrics": m}
