"""Build the data behind the demo page from the real pipeline: train three challengers in MLflow,
run each through the gate, simulate a week of SLO traffic, and list the Pulumi resources.

Writes site/public/{model.int8.onnx, model.onnx, demo.json} and site/src/fixture.json.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import warnings
from pathlib import Path
from typing import Any

os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
warnings.filterwarnings("ignore")

import mlflow  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402
from mlflow.tracking import MlflowClient  # noqa: E402

from etaline import onnx_model  # noqa: E402
from etaline.data import ZONES, generate  # noqa: E402
from etaline.features import FEATURES, matrix, vector  # noqa: E402
from etaline.promote import promote  # noqa: E402
from etaline.slo import firing, load, prometheus_rules  # noqa: E402
from etaline.train import MODEL_NAME, TrainConfig, train  # noqa: E402
from etaline.warehouse import DuckDBWarehouse  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PUBLIC = ROOT / "site" / "public"
SRC = ROOT / "site" / "src"


def registry(uri: str) -> list[dict[str, Any]]:
    wh = DuckDBWarehouse(generate())
    history = []
    candidates = [
        ("first model", TrainConfig(hidden=(8,), max_iter=60)),
        ("wider network", TrainConfig(hidden=(64, 32))),
        ("quick retrain, 6 epochs", TrainConfig(hidden=(64, 32), max_iter=6)),
    ]
    for label, cfg in candidates:
        res = train(wh, cfg, uri)
        gate = promote(uri, ROOT / "config" / "gate.yaml")
        m = res["metrics"]
        history.append(
            {
                "version": res["version"],
                "label": label,
                "hidden": "x".join(map(str, cfg.hidden)),
                "run_id": res["run_id"],
                "metrics": {k: round(v, 4) for k, v in m.items()},
                "gate": gate,
            }
        )
    return history


def slo_week(spec_path: Path) -> dict[str, Any]:
    spec = load(spec_path)
    step = 300
    n = 7 * 24 * 12
    t = np.arange(n)
    hour = (t * step / 3600) % 24
    rng = np.random.default_rng(3)
    traffic = 40 + 260 * np.exp(-((hour - 12.8) ** 2) / 1.5) + 380 * np.exp(-((hour - 19.6) ** 2) / 2.5)
    total = rng.poisson(traffic * 5).astype(float)  # requests per 5 minutes
    bad_avail = rng.binomial(total.astype(int), 0.0004).astype(float)
    slow = rng.binomial(total.astype(int), 0.003).astype(float)
    events = []
    # Tuesday evening: a bad deploy returns errors for 25 minutes until it is rolled back.
    s = (1 * 24 + 19) * 12 + 6
    bad_avail[s : s + 5] = total[s : s + 5] * 0.35
    events.append({"at": int(s), "what": "Bad deploy: 35% of requests fail for 25 minutes, then rolled back"})
    # Thursday: a noisy neighbour slows 15% of requests for three hours around lunch.
    s2 = (3 * 24 + 11) * 12
    slow[s2 : s2 + 36] = total[s2 : s2 + 36] * 0.15
    events.append({"at": int(s2), "what": "Slow host: 15% of requests take over 100 ms for three hours"})

    out: dict[str, Any] = {"step_seconds": step, "total": total.tolist(), "events": events, "slos": {}}
    for slo in spec.slos:
        bad = slow if slo.threshold_seconds else bad_avail
        good = total - bad
        budget_total = slo.budget * total.sum() * (spec.window_days / 7)  # this week's share of 28 days
        spent = np.cumsum(bad) / budget_total
        alerts = []
        for a in spec.alerts:
            f = firing(good, total, slo, a, step)
            starts = np.flatnonzero(f & ~np.r_[False, f[:-1]])
            ends = np.flatnonzero(f & ~np.r_[f[1:], False])
            alerts += [
                {
                    "severity": a.severity,
                    "burn_rate": a.burn_rate,
                    "long": a.long,
                    "short": a.short,
                    "start": int(b),
                    "end": int(e),
                }
                for b, e in zip(starts, ends, strict=True)
            ]
        out["slos"][slo.name] = {
            "objective": slo.objective,
            "description": slo.description,
            "good_ratio": float(good.sum() / total.sum()),
            "budget_spent": [round(float(v), 4) for v in spent[::6]],  # every 30 min
            "alerts": alerts,
        }
    out["rules"] = yaml.safe_dump(prometheus_rules(spec), sort_keys=False, width=140)
    return out


def infra_resources() -> list[dict[str, str]]:
    code = (
        "import json, sys, pulumi\n"
        "sys.path.insert(0, 'infra')\n"
        "seen = []\n"
        "class M(pulumi.runtime.Mocks):\n"
        "    def new_resource(self, a):\n"
        "        seen.append((a.typ, a.name)); return a.name + '-id', dict(a.inputs)\n"
        "    def call(self, a): return {}, None\n"
        "pulumi.runtime.set_mocks(M(), preview=False)\n"
        "import etaline_infra\n"
        "etaline_infra.stack()\n"
        "import asyncio; asyncio.get_event_loop().run_until_complete(asyncio.sleep(0.5))\n"
        "print(json.dumps(seen))\n"
    )
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, check=True)
    seen = json.loads(out.stdout.strip().splitlines()[-1])
    return [{"type": t.split(":")[1].split("/")[0] + "/" + t.split(":")[-1], "name": n} for t, n in seen]


def main() -> None:
    PUBLIC.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        uri = f"sqlite:///{tmp}/mlflow.db"
        history = registry(uri)
        mlflow.set_tracking_uri(uri)
        client = MlflowClient(uri, uri)
        champ = client.get_model_version_by_alias(MODEL_NAME, "champion")
        model_dir = Path(
            mlflow.artifacts.download_artifacts(run_id=champ.run_id, artifact_path="model", tracking_uri=uri)
        )
        for f in ("model.int8.onnx", "model.onnx"):
            shutil.copy(model_dir / f, PUBLIC / f)
        profile = json.loads((model_dir / "zone_profile.json").read_text())
        sess8 = onnx_model.session(model_dir / "model.int8.onnx")
        interval = json.loads(sess8.get_modelmeta().custom_metadata_map["interval"])

        # Fixture: the browser must build the same vectors and get the same predictions.
        feats = DuckDBWarehouse(generate()).query("features").dropna().sample(20, random_state=1)
        x = matrix(feats)
        fixture = {
            "rows": [
                {k: (v.isoformat() if hasattr(v, "isoformat") else v) for k, v in r.items()}
                for r in feats.drop(columns=["created_at", "order_id"]).to_dict("records")
            ],
            "vectors": [vector(r) for r in feats.to_dict("records")],
            "int8": onnx_model.predict(sess8, x).tolist(),
        }
        (SRC / "fixture.json").write_text(json.dumps(fixture))

        # The order the page opens on, answered here so it shows before the browser has the model.
        now = next(p for p in profile if p["zone"] == "Harbour" and p["hour"] == 19)
        row = {
            "zone": "Harbour",
            "distance_km": 2.4,
            "prep_minutes": 12,
            "items": 2,
            "raining": 0,
            "courier_load": 1.6,
            "weekend": 0,
            "hour_of_day": 19.5,
            "zone_avg_minutes_7d": now["zone_avg_minutes_7d"],
            "zone_orders_last_hour": now["orders_per_hour"],
        }
        opening = np.array([vector(row)], dtype=np.float32)
        first = {
            "row": row,
            "int8": float(onnx_model.predict(sess8, opening)[0]),
            "fp32": float(onnx_model.predict(onnx_model.session(model_dir / "model.onnx"), opening)[0]),
        }

    demo = {
        "features": FEATURES,
        "zones": ZONES,
        "zone_profile": profile,
        "interval": interval,
        "champion": int(champ.version),
        "first": first,
        "registry": history,
        "slo": slo_week(ROOT / "config" / "slo.yaml"),
        "infra": infra_resources(),
        "gate": yaml.safe_load((ROOT / "config" / "gate.yaml").read_text()),
    }
    lt = ROOT / "loadtest.json"
    if lt.exists():
        demo["loadtest"] = json.loads(lt.read_text())
    (PUBLIC / "demo.json").write_text(json.dumps(demo))
    for v in history:
        failed = [f"{c['name']} {c['value']:.2f}" for c in v["gate"]["checks"] if not c["ok"]]
        print(
            f"v{v['version']}: int8 MAE {v['metrics']['int8_mae']}, "
            + (f"blocked: {failed}" if failed else "passed")
        )
    print(f"champion v{champ.version}; demo data in {PUBLIC}")


if __name__ == "__main__":
    main()
