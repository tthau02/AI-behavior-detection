"""Phase 2 tests for ONNX Runtime CUDA/CPU, TensorRT check, NVDEC reader, EventBus, Multi-Camera, REST/WS & gRPC."""

from __future__ import annotations

import threading
import time
from pathlib import Path

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

from core.config import AppConfig, ONNXConfig, PreprocessingConfig
from core.exceptions import TensorRTUnavailableError
from data.manifest import ClassMapping
from data.transforms import VideoPreprocessor
from inference.accelerators import (
    ONNXRuntimeBehaviorRunner,
    PyTorchBehaviorRunner,
    check_tensorrt_availability,
    export_onnx_to_tensorrt,
)
from inference.onnx_exporter import ONNXExporter
from inference.stream_reader import ThreadedStreamReader
from models.checkpoint import save_checkpoint
from models.factory import ModelFactory
from services.api import create_app
from services.camera_manager import CameraSpec, MultiCameraOrchestrator
from services.event_bus import CompositeEventPublisher, FileJSONLQueuePublisher, InMemoryEventBus
from services.grpc_service import BehaviorDetectionGrpcClient, BehaviorDetectionGrpcServer
from utils.synthetic import create_synthetic_video


def _make_lightweight_checkpoint(tmp_path: Path) -> Path:
    model = ModelFactory.create("r3d_18", num_classes=2, pretrained=False)
    prep = VideoPreprocessor(PreprocessingConfig(num_frames=8, image_size=64, resize_short_side=72))
    return save_checkpoint(
        path=tmp_path / "svc_model.pth",
        model=model,
        class_mapping=ClassMapping.from_classes(["normal", "fighting"]),
        preprocessing_metadata=prep.to_metadata(),
        config_dict={},
        epoch=1,
        best_metric=0.6,
    )


def test_onnxruntime_cpu_and_cuda_runner_parity(tmp_path: Path) -> None:
    ckpt = _make_lightweight_checkpoint(tmp_path)
    onnx_res = ONNXExporter(ckpt).export(
        output_path=tmp_path / "svc_model.onnx",
        onnx_config=ONNXConfig(opset_version=18, dynamic_batch=True, verify_batch_sizes=[1, 2]),
    )
    pt_runner = PyTorchBehaviorRunner(ckpt, device="cpu", amp_enabled=False)
    ort_cpu = ONNXRuntimeBehaviorRunner(onnx_res.onnx_path, use_cuda=False, require_cuda=False)

    sample = np.random.default_rng(1).standard_normal((2, 3, 8, 64, 64)).astype(np.float32)
    pt_probs = pt_runner.predict_proba(sample)
    cpu_probs = ort_cpu.predict_proba(sample)
    assert np.allclose(pt_probs, cpu_probs, atol=1e-3, rtol=1e-3)

    # If CUDA is available on this host, also verify real ONNX Runtime CUDAExecutionProvider!
    if torch.cuda.is_available():
        ort_cuda = ONNXRuntimeBehaviorRunner(onnx_res.onnx_path, use_cuda=True, require_cuda=True)
        assert ort_cuda.backend_name == "onnx_cuda"
        cuda_probs = ort_cuda.predict_proba(sample)
        assert np.allclose(pt_probs, cuda_probs, atol=1e-3, rtol=1e-3)


def test_tensorrt_availability_honesty(tmp_path: Path) -> None:
    status = check_tensorrt_availability()
    assert "available" in status
    if not status["available"]:
        dummy_onnx = tmp_path / "dummy.onnx"
        dummy_onnx.write_bytes(b"placeholder")
        with pytest.raises(TensorRTUnavailableError):
            export_onnx_to_tensorrt(dummy_onnx, tmp_path / "dummy.engine")


def test_nvdec_stream_reader_clean_decode_and_shutdown(tmp_path: Path) -> None:
    vid = create_synthetic_video(tmp_path / "nvdec_sample.mp4", num_frames=24, fps=12.0, width=160, height=120)
    with ThreadedStreamReader(
        source=str(vid),
        max_buffer_frames=40,
        nvdec_enabled=True,
        pace_file_playback=False,
    ) as reader:
        deadline = time.monotonic() + 5.0
        while reader.buffer_length == 0 and time.monotonic() < deadline:
            time.sleep(0.05)
        assert reader.buffer_length > 0
        sampled = reader.sample_time_window(window_duration_sec=2.0, num_frames=8)
        assert sampled is not None
        assert sampled[0].shape == (8, 120, 160, 3)


def test_fastapi_rest_websocket_and_multicamera_orchestrator(tmp_path: Path) -> None:
    ckpt = _make_lightweight_checkpoint(tmp_path)
    vid1 = create_synthetic_video(tmp_path / "cam1.mp4", num_frames=30, fps=15.0, pattern="normal", seed=1)
    vid2 = create_synthetic_video(tmp_path / "cam2.mp4", num_frames=30, fps=15.0, pattern="fighting", seed=2)

    cfg = AppConfig()
    cfg.service.max_cameras = 3
    runner = PyTorchBehaviorRunner(ckpt, device="cpu", amp_enabled=False)
    bus = InMemoryEventBus()
    jsonl_path = tmp_path / "queue.jsonl"
    file_pub = FileJSONLQueuePublisher(jsonl_path)
    app = create_app(runner=runner, config=cfg, event_bus=bus, extra_publishers=[file_pub])

    with TestClient(app) as client:
        # 1. Health check
        h = client.get("/api/v1/health")
        assert h.status_code == 200
        assert h.json()["status"] == "ok"
        assert h.json()["phase"] == "phase_2"

        # 2. Models endpoint lists all 6 ModelFactory architectures
        m = client.get("/api/v1/models")
        assert m.status_code == 200
        assert "x3d_m" in m.json()["registered_architectures"]
        assert "slowfast_r50" in m.json()["registered_architectures"]
        assert "videomae" in m.json()["registered_architectures"]

        # 3. Video prediction endpoint
        p = client.post("/api/v1/predict/video", json={"video_path": str(vid1), "window_duration_sec": 1.0, "stride_sec": 1.0})
        assert p.status_code == 200
        assert len(p.json()["windows"]) >= 1

        # 4. Multi-camera registration, listing, and deletion
        c1 = client.post("/api/v1/cameras", json={"camera_id": "cam_entrance", "source": str(vid1), "inference_interval_sec": 0.1, "pace_file_playback": False, "loop_file": True})
        c2 = client.post("/api/v1/cameras", json={"camera_id": "cam_hallway", "source": str(vid2), "inference_interval_sec": 0.1, "pace_file_playback": False, "loop_file": True})
        assert c1.status_code == 201 and c2.status_code == 201

        time.sleep(0.4)
        cams = client.get("/api/v1/cameras").json()
        assert cams["count"] == 2
        assert any(c["inferences_count"] >= 1 for c in cams["cameras"])

        # 5. WebSocket event push + credential redaction check
        with client.websocket_connect("/ws/v1/events") as ws:
            hello = ws.receive_json()
            assert hello["type"] == "connected"
            CompositeEventPublisher([bus, file_pub]).publish(
                {
                    "event_id": "evt_ws_1",
                    "camera_id": "cam_entrance",
                    "label": "fighting",
                    "confidence": 0.91,
                    "source": "rtsp://admin:TopSecret@192.168.1.20:554/stream",
                }
            )
            pushed = ws.receive_json()
            assert pushed["type"] == "behavior_event"
            assert pushed["data"]["event_id"] == "evt_ws_1"
            assert "TopSecret" not in pushed["data"]["source"]

        assert jsonl_path.exists()
        assert "TopSecret" not in jsonl_path.read_text(encoding="utf-8")

        evts = client.get("/api/v1/events", params={"camera_id": "cam_entrance"}).json()
        assert evts["count"] == 1

        # 6. Dynamic webhook config & ROI telemetry + snapshot endpoint
        wh = client.post("/api/v1/webhook", json={"webhook_url": "http://127.0.0.1:3001/api/cameras/ai/webhook"})
        assert wh.status_code == 200
        assert wh.json()["configured"] is True

        c_roi = client.post(
            "/api/v1/cameras",
            json={
                "camera_id": "cam_hallway",
                "source": str(vid2),
                "roi_tracking_enabled": True,
                "detector_backend": "motion_fallback",
                "inference_interval_sec": 0.1,
                "min_consecutive_detections": 1,
                "pace_file_playback": False,
                "loop_file": True,
                "replace_if_exists": True,
            },
        )
        assert c_roi.status_code == 201
        time.sleep(0.4)
        cam_status = client.get("/api/v1/cameras").json()["cameras"]
        hall = next(c for c in cam_status if c["camera_id"] == "cam_hallway")
        assert hall["roi_tracking_enabled"] is True
        assert isinstance(hall["last_rois"], list)
        assert isinstance(hall["last_probs"], dict)

        bad_snap = client.get("/api/v1/events/nonexistent_evt/snapshot")
        assert bad_snap.status_code == 404

        # 7. Lightweight person_tracking mode
        c_track = client.post(
            "/api/v1/cameras",
            json={
                "camera_id": "cam_hallway",
                "source": str(vid2),
                "analysis_mode": "person_tracking",
                "detector_backend": "motion_fallback",
                "inference_interval_sec": 0.1,
                "pace_file_playback": False,
                "loop_file": True,
                "replace_if_exists": True,
            },
        )
        assert c_track.status_code == 201
        time.sleep(0.35)
        track_status = next(
            c for c in client.get("/api/v1/cameras").json()["cameras"] if c["camera_id"] == "cam_hallway"
        )
        assert track_status["analysis_mode"] == "person_tracking"
        assert track_status["last_label"] == "tracking"
        assert isinstance(track_status["last_tracks"], list)
        assert isinstance(track_status["persons_count"], int)

        d1 = client.delete("/api/v1/cameras/cam_entrance")
        assert d1.status_code == 200


def test_delete_events_clears_bus_jsonl_and_snapshots(tmp_path: Path) -> None:
    ckpt = _make_lightweight_checkpoint(tmp_path)
    cfg = AppConfig()
    snap_dir = tmp_path / "snapshots"
    snap_dir.mkdir(parents=True, exist_ok=True)
    snap_file = snap_dir / "evt_test_1.jpg"
    snap_file.write_bytes(b"\xff\xd8\xff\xd9")
    cfg.service.snapshot_dir = str(snap_dir)

    queue_file = tmp_path / "event_queue.jsonl"
    jsonl_pub = FileJSONLQueuePublisher(queue_file)
    bus = InMemoryEventBus()
    sample_event = {
        "event_id": "evt_test_1",
        "camera_id": "cam_1",
        "label": "fighting",
        "confidence": 0.92,
    }
    bus.publish(sample_event)
    jsonl_pub.publish(sample_event)
    assert queue_file.exists()

    runner = PyTorchBehaviorRunner(ckpt, device="cpu", amp_enabled=False)
    app = create_app(runner=runner, config=cfg, event_bus=bus, extra_publishers=[jsonl_pub])
    with TestClient(app) as client:
        before = client.get("/api/v1/events").json()
        assert before["count"] == 1

        cleared = client.delete("/api/v1/events")
        assert cleared.status_code == 200
        body = cleared.json()
        assert body["cleared"] is True
        assert body["deleted_events"] == 1
        assert body["deleted_snapshots"] == 1

        after = client.get("/api/v1/events").json()
        assert after["count"] == 0
        assert not snap_file.exists()
        assert not queue_file.exists()


def test_grpc_server_and_client_roundtrip(tmp_path: Path) -> None:
    ckpt = _make_lightweight_checkpoint(tmp_path)
    vid = create_synthetic_video(tmp_path / "grpc_sample.mp4", num_frames=16, fps=10.0)
    cfg = AppConfig()
    runner = PyTorchBehaviorRunner(ckpt, device="cpu", amp_enabled=False)
    bus = InMemoryEventBus()
    orch = MultiCameraOrchestrator(runner=runner, config=cfg, publisher=bus)

    server = BehaviorDetectionGrpcServer(
        runner=runner,
        config=cfg,
        orchestrator=orch,
        event_bus=bus,
        host="127.0.0.1",
        port=0,  # Ephemeral free port
    )
    bound_port = server.start()
    client = BehaviorDetectionGrpcClient(f"127.0.0.1:{bound_port}")
    try:
        health = client.health_check()
        assert health["status"] == "ok"
        assert health["architecture"] == "r3d_18"

        cams = client.list_cameras()
        assert cams["count"] == 0

        pred = client.predict_video({"video_path": str(vid), "window_duration_sec": 1.0, "stride_sec": 1.0})
        assert len(pred["windows"]) >= 1

        # Stream 1 event through gRPC server-streaming RPC
        def _publish_later() -> None:
            time.sleep(0.15)
            bus.publish({"event_id": "evt_grpc_1", "camera_id": "cam_1", "label": "fighting"})

        t = threading.Thread(target=_publish_later, daemon=True)
        t.start()
        streamed = list(client.stream_events({"camera_id": "cam_1", "max_events": 1}))
        t.join(timeout=2.0)
        assert len(streamed) == 1
        assert streamed[0]["event_id"] == "evt_grpc_1"
    finally:
        client.close()
        server.stop()
        orch.stop_all()
