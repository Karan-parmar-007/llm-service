"""Solar module fault classifier on CPU: ONNX Runtime, no torch.

Everything is imported lazily so a gateway without the files still starts; it
simply answers 404 on /vision/classify.
"""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import os
import threading
import time

log = logging.getLogger("gateway.vision")

MODEL_NAME = "resnet18-solar"
HEIGHT = 40
WIDTH = 24
MAX_COUNT = 512
ONNX_FILE = "defect.onnx"
LABELS_FILE = "labels.json"


def model_dir() -> str:
    return os.path.expanduser(os.environ.get("VISION_MODEL_DIR", "~/models/solar/model"))


def wanted() -> bool:
    return os.environ.get("VISION_ENABLED", "0").strip() == "1"


def files_present() -> bool:
    folder = model_dir()
    return os.path.isfile(os.path.join(folder, ONNX_FILE)) and os.path.isfile(
        os.path.join(folder, LABELS_FILE)
    )


def enabled() -> bool:
    return wanted() and files_present()


def normalise_crop(crop):
    """Per-crop z-score. Same formula as tools/solar/train.py."""
    import numpy as np

    x = np.asarray(crop, dtype=np.float64)
    mean = float(x.mean())
    std = float(x.std())
    return ((x - mean) / (std + 1e-3)).astype(np.float32)


def _sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def onnx_sha() -> str:
    return _sha256(os.path.join(model_dir(), ONNX_FILE))


def health():
    if not wanted():
        return "off"
    if not files_present():
        return "off: model files missing"
    return {"status": "ok", "model": MODEL_NAME, "sha": onnx_sha()[:12]}


def _softmax(logits):
    import numpy as np

    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


class Classifier:
    def __init__(self) -> None:
        import onnxruntime as ort

        folder = model_dir()
        options = ort.SessionOptions()
        options.intra_op_num_threads = max(1, int(os.environ.get("VISION_THREADS", "4")))
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            os.path.join(folder, ONNX_FILE), options, providers=["CPUExecutionProvider"]
        )
        with open(os.path.join(folder, LABELS_FILE), encoding="utf-8") as handle:
            loaded = json.load(handle)
        self.labels = list(loaded["labels"] if isinstance(loaded, dict) else loaded)
        self.sha = onnx_sha()
        self.input_name = self.session.get_inputs()[0].name

    def classify(self, crops) -> list[dict]:
        import numpy as np

        batch = np.stack([normalise_crop(crop) for crop in crops], axis=0)[:, None, :, :]
        batch = np.asarray(batch, dtype=np.float32)
        logits = self.session.run(None, {self.input_name: batch})[0]
        probs = _softmax(np.asarray(logits, dtype=np.float32))
        results = []
        for row in probs:
            index = int(row.argmax())
            results.append(
                {
                    "label": self.labels[index],
                    "confidence": float(row[index]),
                    "probs": [float(value) for value in row],
                }
            )
        return results


_instance: Classifier | None = None
_lock = threading.Lock()


def get() -> Classifier:
    global _instance
    with _lock:
        if _instance is None:
            _instance = Classifier()
            log.info("Vision model loaded from %s", model_dir())
        return _instance


def reset() -> None:
    global _instance
    with _lock:
        _instance = None


def handle(body: dict) -> tuple[dict, int]:
    """Validate a /vision/classify body and run the model. Returns (payload, status)."""
    import numpy as np

    if not isinstance(body, dict):
        return {"detail": "JSON object required"}, 400

    try:
        count = int(body.get("count"))
        height = int(body.get("height"))
        width = int(body.get("width"))
    except (TypeError, ValueError):
        return {"detail": "count, height and width must be integers"}, 400

    if count > MAX_COUNT:
        return {"detail": f"At most {MAX_COUNT} crops per call"}, 413
    if count < 1:
        return {"detail": "count must be at least 1"}, 400
    if str(body.get("dtype") or "") != "uint16":
        return {"detail": "dtype must be uint16"}, 400
    if height != HEIGHT or width != WIDTH:
        return {"detail": f"crops must be {HEIGHT}x{WIDTH}"}, 400

    raw_b64 = body.get("data")
    if not isinstance(raw_b64, str) or not raw_b64:
        return {"detail": "data is required"}, 400
    try:
        raw = base64.b64decode(raw_b64, validate=False)
    except Exception:
        return {"detail": "data must be base64"}, 400

    expected = count * HEIGHT * WIDTH * 2
    if len(raw) != expected:
        return {"detail": f"data must be {expected} bytes of little-endian uint16"}, 400

    crops = np.frombuffer(raw, dtype="<u2").reshape(count, HEIGHT, WIDTH)
    started = time.perf_counter()
    classifier = get()
    results = classifier.classify(crops)
    elapsed_ms = int(round((time.perf_counter() - started) * 1000))
    return {
        "model": MODEL_NAME,
        "sha": classifier.sha[:12],
        "labels": list(classifier.labels),
        "results": results,
        "ms": elapsed_ms,
    }, 200
