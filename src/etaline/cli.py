"""Command line: etaline generate | train | promote | pull | cycle | serve | slo | loadtest."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
import warnings
from pathlib import Path

import yaml

os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
warnings.filterwarnings("ignore", category=UserWarning)

DEFAULT_TRACKING = os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
ROOT = Path.cwd()


def _warehouse(args: argparse.Namespace):  # type: ignore[no-untyped-def]
    if args.bigquery:
        from .warehouse import BigQueryWarehouse

        project, dataset = args.bigquery.split(".", 1)
        return BigQueryWarehouse(project, dataset)
    from .warehouse import DuckDBWarehouse

    return DuckDBWarehouse(args.orders)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="etaline")
    sub = p.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("generate", help="write the made-up orders table")
    g.add_argument("--out", default="data/orders.parquet")
    g.add_argument("--days", type=int, default=60)

    t = sub.add_parser("train", help="train, quantize and register a new challenger")
    t.add_argument("--orders", default="data/orders.parquet")
    t.add_argument("--bigquery", help="PROJECT.DATASET to read features from BigQuery instead")
    t.add_argument("--hidden", default="64,32")
    t.add_argument("--tracking-uri", default=DEFAULT_TRACKING)

    pr = sub.add_parser("promote", help="run the gate; move the champion alias if it passes")
    pr.add_argument("--gate", default="config/gate.yaml")
    pr.add_argument("--tracking-uri", default=DEFAULT_TRACKING)
    pr.add_argument("--dry-run", action="store_true")
    pr.add_argument("--markdown", help="also write the gate table to this file")

    pl = sub.add_parser("pull", help="download the champion's ONNX files for serving")
    pl.add_argument("--alias", default="champion")
    pl.add_argument("--out", default="models/current")
    pl.add_argument("--tracking-uri", default=DEFAULT_TRACKING)

    cy = sub.add_parser("cycle", help="the weekly job: train, gate and publish, keeping the registry")
    cy.add_argument("--state", required=True, help="folder that outlives the job (a mounted bucket)")
    cy.add_argument("--orders", default="data/orders.parquet")
    cy.add_argument("--bigquery", help="PROJECT.DATASET to read features from BigQuery instead")
    cy.add_argument("--gate", default="config/gate.yaml")

    s = sub.add_parser("serve", help="run the prediction API")
    s.add_argument("--model-dir", help="default: $ETALINE_MODEL_DIR, then models/current")
    s.add_argument("--port", type=int, default=8080)

    so = sub.add_parser("slo", help="SLO tooling")
    so_sub = so.add_subparsers(dest="slo_cmd", required=True)
    r = so_sub.add_parser("rules", help="write Prometheus recording and burn-rate alert rules")
    r.add_argument("--spec", default="config/slo.yaml")
    r.add_argument("--out", default="-")

    lt = sub.add_parser("loadtest", help="load the API and check it against the SLOs")
    lt.add_argument("--url", default="http://localhost:8080")
    lt.add_argument("--requests", type=int, default=2000)
    lt.add_argument("--spec", default="config/slo.yaml")
    lt.add_argument("--json", help="also write the results to this file")

    args = p.parse_args(argv)

    if args.cmd == "generate":
        from .data import GenConfig, generate

        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        df = generate(GenConfig(days=args.days))
        df.to_parquet(out, index=False)
        print(f"{len(df)} orders -> {out}")

    elif args.cmd == "train":
        from .train import TrainConfig, train

        hidden = tuple(int(h) for h in args.hidden.split(","))
        res = train(_warehouse(args), TrainConfig(hidden=hidden), args.tracking_uri)
        m = res["metrics"]
        print(
            f"version {res['version']} (run {res['run_id'][:8]}): test MAE {m['test_mae']:.2f} min, "
            f"baseline {m['baseline_test_mae']:.2f}, int8 {m['int8_size_kb']:.1f} KB vs "
            f"{m['fp32_size_kb']:.1f} KB, int8 MAE {m['int8_mae_increase_pct']:+.2f}%"
        )

    elif args.cmd == "promote":
        from .promote import markdown, promote

        rep = promote(args.tracking_uri, Path(args.gate), args.dry_run)
        md = markdown(rep)
        print(md)
        if args.markdown:
            Path(args.markdown).write_text(md)
        Path("gate-report.json").write_text(json.dumps(rep, indent=1))
        if not rep["passed"]:
            raise SystemExit(1)

    elif args.cmd == "pull":
        import mlflow
        from mlflow.tracking import MlflowClient

        from .train import MODEL_NAME

        mlflow.set_tracking_uri(args.tracking_uri)
        mlflow.set_registry_uri(args.tracking_uri)
        mv = MlflowClient().get_model_version_by_alias(MODEL_NAME, args.alias)
        out = Path(args.out)
        # Replaces what's there, so it must be a model this command put there and not someone's folder.
        if out.exists() and any(out.iterdir()) and not (out / "model.int8.onnx").exists():
            raise SystemExit(f"{out} has files in it that aren't a model; choose an empty folder")
        if out.exists():
            shutil.rmtree(out)
        tmp = Path(mlflow.artifacts.download_artifacts(run_id=mv.run_id, artifact_path="model"))
        shutil.copytree(tmp, out)
        (out / "VERSION").write_text(f"{MODEL_NAME}/{mv.version}\n")
        print(f"{MODEL_NAME} version {mv.version} ({args.alias}) -> {out}")

    elif args.cmd == "cycle":
        from .cycle import cycle

        done = cycle(_warehouse(args), Path(args.state), Path(args.gate))
        # A blocked model is the gate doing its job, not a failed run: a retry would only train again.
        ok = done["gate"]["passed"]
        failed = [c["name"] for c in done["gate"]["checks"] if not c["ok"]]
        print(
            json.dumps(
                {
                    "severity": "NOTICE" if ok else "WARNING",
                    "message": f"version {done['version']} " + ("is the champion" if ok else "was blocked"),
                    "failed_checks": failed,
                    "serving": done["serving"],
                }
            )
        )

    elif args.cmd == "serve":
        import uvicorn

        from .serve import create_app

        uvicorn.run(
            create_app(Path(args.model_dir) if args.model_dir else None), host="0.0.0.0", port=args.port
        )

    elif args.cmd == "slo":
        from .slo import load, prometheus_rules

        text = yaml.safe_dump(prometheus_rules(load(Path(args.spec))), sort_keys=False, width=140)
        if args.out == "-":
            print(text)
        else:
            Path(args.out).write_text(text)

    elif args.cmd == "loadtest":
        from .loadtest import run, verdict
        from .slo import load

        spec = load(Path(args.spec))
        lt_res = asyncio.run(run(args.url, args.requests))
        print(
            f"{lt_res.requests} requests at {lt_res.rps:.0f}/s: p50 {lt_res.p50_ms:.1f} ms, "
            f"p95 {lt_res.p95_ms:.1f} ms, p99 {lt_res.p99_ms:.1f} ms, {lt_res.failures} failures"
        )
        results = verdict(lt_res, spec)
        if args.json:
            Path(args.json).write_text(json.dumps(lt_res.__dict__, indent=1))
        for name, ok, detail in results:
            print(f"  {'pass' if ok else 'FAIL'}  {name}: {detail}")
        if not all(ok for _, ok, _ in results):
            raise SystemExit(1)


if __name__ == "__main__":
    main()
