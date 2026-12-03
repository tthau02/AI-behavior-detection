"""Verify SASCO's authenticated camera feed through the AI registration API."""

from __future__ import annotations

import io
import time
from email.message import Message

import cv2
import numpy as np
from fastapi.testclient import TestClient

from core.config import AppConfig, PreprocessingConfig
from data.manifest import ClassMapping
from data.transforms import VideoPreprocessor
from inference.accelerators import BaseInferenceRunner
from services.api import create_app


class _TestRunner(BaseInferenceRunner):
    backend_name = "test"

    def __init__(self) -> None:
        super().__init__(
            class_mapping=ClassMapping.from_classes(["normal", "fighting"]),
            preprocessor=VideoPreprocessor(PreprocessingConfig(num_frames=4, image_size=32)),
            architecture_name="r3d_18",
            device_label="cpu",
        )

    def predict_logits(self, batch_tensor: np.ndarray) -> np.ndarray:
        return np.tile(np.array([[3.0, 0.0]], dtype=np.float32), (len(batch_tensor), 1))


def test_api_reads_authenticated_sasco_mjpeg_feed(monkeypatch) -> None:
    ok, encoded = cv2.imencode(".jpg", np.full((40, 64, 3), 125, dtype=np.uint8))
    assert ok
    jpeg = encoded.tobytes()
    part = f"--sasco-test\r\nContent-Type: image/jpeg\r\nContent-Length: {len(jpeg)}\r\n\r\n".encode() + jpeg + b"\r\n"
    requests: list[tuple[str, str, str, dict[str, str]]] = []

    class FeedResponse(io.BytesIO):
        status = 200

        def __init__(self) -> None:
            super().__init__(part * 100)
            self.headers = Message()
            self.headers["Content-Type"] = "multipart/x-mixed-replace; boundary=sasco-test"

        def read(self, size: int = -1) -> bytes:
            time.sleep(0.015)
            return super().read(size)

    class FeedConnection:
        def __init__(self, host: str, port: int, timeout: int) -> None:
            assert port == 3001 and timeout > 0
            self.host = host

        def request(self, method: str, path: str, headers: dict[str, str]) -> None:
            requests.append((self.host, method, path, headers))

        def getresponse(self) -> FeedResponse:
            return FeedResponse()

        def close(self) -> None:
            pass

    monkeypatch.setattr("inference.sasco_mjpeg_capture.HTTPConnection", FeedConnection)
    feed_path = "/api/cameras/ai/feed/11111111-1111-4111-8111-111111111111"
    payload = {
        "camera_id": "milestone-test",
        "source": f"http://127.0.0.1:3001{feed_path}",
        "source_access_token": "local-test-token",
        "inference_interval_sec": 0.1,
    }
    with TestClient(create_app(_TestRunner(), AppConfig())) as client:
        rejected = client.post("/api/v1/cameras", json={**payload, "source": f"http://192.0.2.1:3001{feed_path}"})
        assert rejected.status_code == 400
        assert not requests

        started = client.post("/api/v1/cameras", json=payload)
        assert started.status_code == 201, started.text
        assert started.json()["decoder"] == "mjpeg"
        for _ in range(40):
            status = client.get("/api/v1/cameras").json()["cameras"][0]
            if status["inferences_count"] > 0:
                break
            time.sleep(0.05)
        assert status["inferences_count"] > 0
        assert "local-test-token" not in str(status)
        assert requests == [("127.0.0.1", "GET", feed_path, {"Authorization": "Bearer local-test-token"})]
