"""The weekly retraining job: train, gate, and hand the champion to the API, with everything that has
to last kept in one folder (a Cloud Storage bucket mounted into the job and the API on GCP):

    mlflow.db              the registry: runs, versions and which one is the champion
    artifacts/             what each run logged
    models/v3/             a champion's files, as the API loads them
    models/CHAMPION        the folder the API should serve, e.g. "v3"

A Cloud Run job starts with an empty disk every week. Without the registry from last time there is
no champion to compare with, and every model that clears the absolute bars would ship.
"""

from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path
from typing import Any

import mlflow
from mlflow.tracking import MlflowClient

from .promote import promote
from .train import MODEL_NAME, TrainConfig, train
from .warehouse import Warehouse

POINTER = "CHAMPION"


def _replace(text_or_file: str | Path, target: Path) -> None:
    """Writes next to the target and then renames, so nobody reads half a file."""
    part = target.with_suffix(target.suffix + ".part")
    if isinstance(text_or_file, Path):
        shutil.copyfile(text_or_file, part)
    else:
        part.write_text(text_or_file)
    os.replace(part, target)


def publish(tracking_uri: str, models: Path) -> str | None:
    """Puts the champion where the API looks. Safe to repeat: a run that died halfway is caught up."""
    client = MlflowClient(tracking_uri, tracking_uri)
    aliases = client.get_registered_model(MODEL_NAME).aliases
    if "champion" not in aliases:
        return None
    mv = client.get_model_version_by_alias(MODEL_NAME, "champion")
    name = f"v{mv.version}"
    pointer = models / POINTER
    if pointer.exists() and pointer.read_text().strip() == name:
        return name
    target = models / name
    target.mkdir(parents=True, exist_ok=True)
    src = Path(
        mlflow.artifacts.download_artifacts(
            run_id=mv.run_id, artifact_path="model", tracking_uri=tracking_uri
        )
    )
    for f in sorted(src.iterdir()):
        shutil.copyfile(f, target / f.name)
    (target / "VERSION").write_text(f"{MODEL_NAME}/{mv.version}\n")
    # Last, once every file is there: this is what makes the API switch.
    _replace(name, pointer)
    return name


def cycle(wh: Warehouse, state: Path, gate: Path, cfg: TrainConfig | None = None) -> dict[str, Any]:
    state.mkdir(parents=True, exist_ok=True)
    kept = state / "mlflow.db"
    with tempfile.TemporaryDirectory() as tmp:
        # SQLite needs a real disk, so it works on a copy and puts it back when the week's work is done.
        db = Path(tmp) / "mlflow.db"
        if kept.exists():
            shutil.copyfile(kept, db)
        uri = f"sqlite:///{db}"
        trained = train(wh, cfg or TrainConfig(), uri, artifact_root=state / "artifacts")
        report = promote(uri, gate)
        _replace(db, kept)
        serving = publish(uri, state / "models")
    return {"version": trained["version"], "serving": serving, "gate": report}
