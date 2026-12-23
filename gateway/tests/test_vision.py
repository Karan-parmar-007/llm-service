from __future__ import annotations

import base64
import importlib.util
from pathlib import Path

import numpy as np
import pytest

import app as gateway
import vision


LABELS = [
    "Cell",
    "Cell-Multi",
    "Cracking",
    "Hot-Spot",
    "Hot-Spot-Multi",
    "Shadowing",
    "Diode",
    "Diode-Multi",
    "Vegetation",
    "Soiling",
    "Offline-Module",
    "No-Anomaly",
]


@pytest.fixture
def client():
    return gateway.app.test_client()


def _payload(count: int, fill: int = 1000) -> dict:
    crops = np.full((count, 40, 24), fill, dtype="<u2")
    return {
        "dtype": "uint16",
        "height": 40,
        "width": 24,
        "count": count,
        "data": base64.b64encode(crops.tobytes()).decode(),
    }


def test_vision_off_gives_404(client, monkeypatch):
    monkeypatch.setenv("VISION_ENABLED", "0")
    response = client.post("/vision/classify", json=_payload(1))
    assert response.status_code == 404


def test_bad_length_gives_400(client, monkeypatch):
    monkeypatch.setattr(vision, "enabled", lambda: True)
    body = _payload(1)
    raw = base64.b64decode(body["data"])[:-2]
    body["data"] = base64.b64encode(raw).decode()
    response = client.post("/vision/classify", json=body)
    assert response.status_code == 400


def test_513_crops_gives_413(client, monkeypatch):
    monkeypatch.setattr(vision, "enabled", lambda: True)
    response = client.post("/vision/classify", json=_payload(513))
    assert response.status_code == 413


def test_missing_token_gives_401_when_flow_token_is_set(client, monkeypatch):
    monkeypatch.setenv("FLOW_TOKEN", "secret-token")
    monkeypatch.setenv("VISION_ENABLED", "1")
    response = client.post("/vision/classify", json=_payload(1))
    assert response.status_code == 401


def test_normalisation_ignores_scale_and_offset():
    rng = np.random.default_rng(0)
    crop = rng.integers(0, 255, size=(40, 24)).astype(np.float64)
    base = vision.normalise_crop(crop)
    shifted = vision.normalise_crop(crop * 12.5 + 3000.0)
    np.testing.assert_allclose(base, shifted, atol=1e-4)


def test_gateway_normalisation_matches_training_copy():
    rng = np.random.default_rng(1)
    crop = rng.normal(size=(40, 24)).astype(np.float32) * 40 + 80
    x = crop.astype(np.float64)
    expected = ((x - float(x.mean())) / (float(x.std()) + 1e-3)).astype(np.float32)
    np.testing.assert_allclose(vision.normalise_crop(crop), expected, rtol=0, atol=0)

    # The training copy lives in the backend repo. CI only checks out this repo.
    train_path = Path(__file__).resolve().parents[3] / "backend" / "tools" / "solar" / "train.py"
    if not train_path.is_file():
        return
    spec = importlib.util.spec_from_file_location("solar_train", train_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    np.testing.assert_allclose(
        vision.normalise_crop(crop), module.normalise_crop(crop), rtol=0, atol=0
    )


def test_stub_session_returns_ordered_results(client, monkeypatch):
    monkeypatch.setattr(vision, "enabled", lambda: True)

    class Stub:
        labels = LABELS
        sha = "abcdef1234567890"

        def classify(self, crops):
            results = []
            for index, _crop in enumerate(crops):
                probs = [0.0] * 12
                label_index = index % 12
                probs[label_index] = 1.0
                results.append(
                    {
                        "label": self.labels[label_index],
                        "confidence": 1.0,
                        "probs": probs,
                    }
                )
            return results

    monkeypatch.setattr(vision, "get", lambda: Stub())
    response = client.post("/vision/classify", json=_payload(3))
    assert response.status_code == 200
    body = response.get_json()
    assert body["model"] == "resnet18-solar"
    assert body["sha"] == "abcdef123456"
    assert body["labels"] == LABELS
    assert [row["label"] for row in body["results"]] == ["Cell", "Cell-Multi", "Cracking"]
    assert "ms" in body
