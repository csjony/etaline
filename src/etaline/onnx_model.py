"""Export to ONNX, quantize to int8, and measure what that costs in accuracy and buys in speed."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import QuantType, quantize_dynamic
from skl2onnx import to_onnx
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# The runtime reports usage to its maker by default; a prediction service has no reason to.
ort.disable_telemetry_events()


def export(pipeline: Pipeline, n_features: int, path: Path, metadata: dict[str, str]) -> Path:
    sample = np.zeros((1, n_features), dtype=np.float32)
    # Sub/Div instead of the ai.onnx.ml Scaler op, so the model runs on any ONNX runtime,
    # including onnxruntime-web in the browser demo.
    scaler = pipeline.named_steps["scale"]
    assert isinstance(scaler, StandardScaler)
    model = to_onnx(pipeline, sample, target_opset=17, options={id(scaler): {"div": "div"}})
    for k, v in metadata.items():
        entry = model.metadata_props.add()
        entry.key, entry.value = k, v
    onnx.save(model, path)
    return path


def quantize(fp32: Path, int8: Path) -> Path:
    # Dynamic quantization: weights stored as int8, activations quantized at run time.
    # The right fit for a small MLP on CPU: no calibration set, smaller file, integer matmuls.
    quantize_dynamic(str(fp32), str(int8), weight_type=QuantType.QInt8)
    return int8


def session(path: Path) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])


def predict(sess: ort.InferenceSession, x: np.ndarray) -> np.ndarray:
    """One order at a time. The int8 model scales its activations to whatever is in the batch, so in
    a batch an order's answer would shift with its neighbours, by up to half a minute here."""
    name = sess.get_inputs()[0].name
    x = x.astype(np.float32)
    return np.array([np.ravel(sess.run(None, {name: row[None]})[0])[0] for row in x], dtype=np.float32)


@dataclass
class Bench:
    size_kb: float
    mae: float
    p50_ms: float
    p95_ms: float
    p99_ms: float

    def to_dict(self) -> dict[str, float]:
        return {k: round(v, 4) for k, v in asdict(self).items()}


def bench(path: Path, x: np.ndarray, y: np.ndarray, repeats: int = 400) -> Bench:
    sess = session(path)
    mae = float(np.mean(np.abs(predict(sess, x) - y)))
    rows = x[:1]
    for _ in range(50):  # warm up
        predict(sess, rows)
    times = []
    for i in range(repeats):
        rows = x[i % len(x) : i % len(x) + 1]
        t0 = time.perf_counter()
        predict(sess, rows)
        times.append((time.perf_counter() - t0) * 1000)
    q = np.percentile(times, [50, 95, 99])
    return Bench(path.stat().st_size / 1024, mae, float(q[0]), float(q[1]), float(q[2]))
