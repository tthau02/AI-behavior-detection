"""Lightweight local gRPC server & client using grpcio (zero protoc codegen required)."""

from __future__ import annotations

import json
import queue
from concurrent import futures
from typing import Any, Iterator

import grpc

from core.config import AppConfig, DetectionTrackingConfig
from core.constants import PRIVACY_AND_SAFETY_NOTICE
from core.logging import get_logger
from inference.accelerators import BaseInferenceRunner
from inference.predictor import VideoPredictor
from inference.stream_reader import is_ffmpeg_nvdec_available
from services.camera_manager import MultiCameraOrchestrator
from services.event_bus import InMemoryEventBus

logger = get_logger(__name__)

SERVICE_NAME = "behavior.detection.v2.BehaviorDetectionService"


def _serialize(obj: dict[str, Any]) -> bytes:
    return json.dumps(obj, ensure_ascii=False).encode("utf-8")


def _deserialize(raw: bytes) -> dict[str, Any]:
    if not raw:
        return {}
    return dict(json.loads(raw.decode("utf-8")))


class BehaviorDetectionGrpcServer:
    """gRPC server exposing HealthCheck, PredictVideo, ListCameras, and StreamEvents."""

    def __init__(
        self,
        runner: BaseInferenceRunner,
        config: AppConfig,
        orchestrator: MultiCameraOrchestrator,
        event_bus: InMemoryEventBus,
        host: str = "127.0.0.1",
        port: int = 50051,
        max_workers: int = 4,
    ) -> None:
        self.runner = runner
        self.config = config
        self.orchestrator = orchestrator
        self.event_bus = event_bus
        self.host = host
        self.port = int(port)
        self._server = grpc.server(futures.ThreadPoolExecutor(max_workers=max_workers))
        self._bound_port: int = 0

        handlers = {
            "HealthCheck": grpc.unary_unary_rpc_method_handler(
                self._health_check,
                request_deserializer=_deserialize,
                response_serializer=_serialize,
            ),
            "PredictVideo": grpc.unary_unary_rpc_method_handler(
                self._predict_video,
                request_deserializer=_deserialize,
                response_serializer=_serialize,
            ),
            "ListCameras": grpc.unary_unary_rpc_method_handler(
                self._list_cameras,
                request_deserializer=_deserialize,
                response_serializer=_serialize,
            ),
            "StreamEvents": grpc.unary_stream_rpc_method_handler(
                self._stream_events,
                request_deserializer=_deserialize,
                response_serializer=_serialize,
            ),
        }
        generic_handler = grpc.method_handlers_generic_handler(SERVICE_NAME, handlers)
        self._server.add_generic_rpc_handlers((generic_handler,))

    def _health_check(self, request: dict[str, Any], context: grpc.ServicerContext) -> dict[str, Any]:
        return {
            "status": "ok",
            "service": SERVICE_NAME,
            "backend": self.runner.backend_name,
            "device": self.runner.device_label,
            "architecture": self.runner.architecture_name,
            "temperature": self.runner.temperature,
            "nvdec_available": is_ffmpeg_nvdec_available(),
            "active_cameras": len(self.orchestrator.list_cameras()),
            "notice": PRIVACY_AND_SAFETY_NOTICE,
        }

    def _predict_video(self, request: dict[str, Any], context: grpc.ServicerContext) -> dict[str, Any]:
        video_path = request.get("video_path")
        if not video_path:
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, "Missing required 'video_path'.")
        det_cfg = None
        if request.get("roi_tracking"):
            det_cfg = DetectionTrackingConfig(
                enabled=True,
                detector_backend=str(request.get("detector_backend", "yolo")),
                device="cuda" if "cuda" in self.runner.device_label else "cpu",
            )
        predictor = VideoPredictor(runner=self.runner, config=self.config, detection_config=det_cfg)
        res = predictor.predict_video(
            video_path=video_path,
            window_duration_sec=request.get("window_duration_sec"),
            stride_sec=request.get("stride_sec"),
            confidence_threshold=request.get("confidence_threshold"),
        )
        return res.to_dict()

    def _list_cameras(self, request: dict[str, Any], context: grpc.ServicerContext) -> dict[str, Any]:
        cams = [c.to_dict() for c in self.orchestrator.list_cameras()]
        return {"count": len(cams), "cameras": cams}

    def _stream_events(
        self, request: dict[str, Any], context: grpc.ServicerContext
    ) -> Iterator[dict[str, Any]]:
        camera_filter = request.get("camera_id")
        max_events = int(request.get("max_events", 0))
        q = self.event_bus.subscribe_sync()
        emitted = 0
        try:
            while context.is_active():
                try:
                    event = q.get(timeout=0.5)
                except queue.Empty:
                    continue
                if camera_filter and event.get("camera_id") != camera_filter:
                    continue
                yield event
                emitted += 1
                if max_events > 0 and emitted >= max_events:
                    break
        finally:
            self.event_bus.unsubscribe_sync(q)

    @property
    def bound_port(self) -> int:
        return self._bound_port

    def start(self) -> int:
        self._bound_port = self._server.add_insecure_port(f"{self.host}:{self.port}")
        self._server.start()
        logger.info("gRPC BehaviorDetectionService listening on %s:%d", self.host, self._bound_port)
        return self._bound_port

    def stop(self, grace_sec: float = 2.0) -> None:
        self._server.stop(grace_sec).wait()


class BehaviorDetectionGrpcClient:
    """Thin client wrapper for calling BehaviorDetectionGrpcServer."""

    def __init__(self, target: str) -> None:
        self.channel = grpc.insecure_channel(target)
        self._health = self.channel.unary_unary(
            f"/{SERVICE_NAME}/HealthCheck",
            request_serializer=_serialize,
            response_deserializer=_deserialize,
        )
        self._predict = self.channel.unary_unary(
            f"/{SERVICE_NAME}/PredictVideo",
            request_serializer=_serialize,
            response_deserializer=_deserialize,
        )
        self._list_cameras = self.channel.unary_unary(
            f"/{SERVICE_NAME}/ListCameras",
            request_serializer=_serialize,
            response_deserializer=_deserialize,
        )
        self._stream_events = self.channel.unary_stream(
            f"/{SERVICE_NAME}/StreamEvents",
            request_serializer=_serialize,
            response_deserializer=_deserialize,
        )

    def health_check(self, timeout: float = 5.0) -> dict[str, Any]:
        return self._health({}, timeout=timeout)

    def predict_video(self, payload: dict[str, Any], timeout: float = 60.0) -> dict[str, Any]:
        return self._predict(payload, timeout=timeout)

    def list_cameras(self, timeout: float = 5.0) -> dict[str, Any]:
        return self._list_cameras({}, timeout=timeout)

    def stream_events(self, payload: dict[str, Any] | None = None) -> Iterator[dict[str, Any]]:
        return self._stream_events(payload or {})

    def close(self) -> None:
        self.channel.close()
