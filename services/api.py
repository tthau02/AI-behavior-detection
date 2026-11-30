"""FastAPI REST & WebSocket service for ASP.NET Core Backend and Angular Dashboard integration."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from core.config import AppConfig, DetectionTrackingConfig
from core.constants import PRIVACY_AND_SAFETY_NOTICE
from core.device import collect_device_info
from core.exceptions import BehaviorDetectionError
from inference.accelerators import BaseInferenceRunner, check_tensorrt_availability
from inference.predictor import VideoPredictor
from inference.stream_reader import is_ffmpeg_nvdec_available
import models  # noqa: F401
from models.factory import ModelFactory
from services.camera_manager import CameraSpec, MultiCameraOrchestrator
from services.event_bus import CompositeEventPublisher, EventPublisher, InMemoryEventBus


class VideoPredictRequest(BaseModel):
    video_path: str = Field(..., description="Local video file path accessible to the AI service.")
    window_duration_sec: float | None = None
    stride_sec: float | None = None
    confidence_threshold: float | None = None
    roi_tracking: bool = False
    detector_backend: str = Field(default="yolo", pattern="^(yolo|motion_fallback)$")


class CameraCreateRequest(BaseModel):
    camera_id: str = Field(..., min_length=1, max_length=64)
    source: str | int = Field(..., description="Webcam index, local video path, or RTSP URL.")
    nvdec_enabled: bool = False
    roi_tracking_enabled: bool = False
    detector_backend: str = Field(default="yolo", pattern="^(yolo|motion_fallback)$")
    inference_interval_sec: float = Field(default=0.5, gt=0.05)
    clip_duration_sec: float = Field(default=2.0, gt=0.2)
    confidence_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    smoothing_window: int = Field(default=3, ge=1)
    min_consecutive_detections: int = Field(default=2, ge=1)
    event_cooldown_sec: float = Field(default=10.0, ge=0.0)
    pace_file_playback: bool = True
    loop_file: bool = False


def create_app(
    runner: BaseInferenceRunner,
    config: AppConfig,
    event_bus: InMemoryEventBus | None = None,
    extra_publishers: list[EventPublisher] | None = None,
    orchestrator: MultiCameraOrchestrator | None = None,
) -> FastAPI:
    """Build FastAPI REST + WebSocket application wired to the shared inference runner."""
    bus = event_bus or InMemoryEventBus()
    publisher: EventPublisher = (
        CompositeEventPublisher([bus, *extra_publishers]) if extra_publishers else bus
    )
    cam_manager = orchestrator or MultiCameraOrchestrator(
        runner=runner, config=config, publisher=publisher
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        yield
        cam_manager.stop_all()
        publisher.close()

    app = FastAPI(
        title=config.service.api_title,
        version="2.0.0",
        description=(
            "Local AI Behavior Detection Service (Phase 2) providing REST, WebSocket, "
            "multi-camera NVDEC orchestration, and calibrated inference for ASP.NET Core / Angular."
        ),
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(config.service.cors_origins),
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.state.runner = runner
    app.state.config = config
    app.state.event_bus = bus
    app.state.orchestrator = cam_manager

    @app.get("/api/v1/health")
    def health_check() -> dict[str, Any]:
        hw = collect_device_info("auto")
        return {
            "status": "ok",
            "phase": "phase_2",
            "backend": runner.backend_name,
            "device": runner.device_label,
            "architecture": runner.architecture_name,
            "temperature": runner.temperature,
            "recommended_threshold": runner.recommended_threshold,
            "nvdec_available": is_ffmpeg_nvdec_available(),
            "tensorrt": check_tensorrt_availability(),
            "active_cameras": len(cam_manager.list_cameras()),
            "max_cameras": cam_manager.max_cameras,
            "gpu_name": hw.gpu_name,
            "total_vram_mb": hw.total_vram_mb,
            "notice": PRIVACY_AND_SAFETY_NOTICE,
        }

    @app.get("/api/v1/models")
    def list_models() -> dict[str, Any]:
        return {
            "registered_architectures": ModelFactory.available_models(),
            "active_model": {
                "architecture": runner.architecture_name,
                "backend": runner.backend_name,
                "device": runner.device_label,
                "classes": runner.class_mapping.classes,
                "temperature": runner.temperature,
                "recommended_confidence_threshold": runner.recommended_threshold,
                "preprocessing": runner.preprocessor.to_metadata(),
            },
        }

    @app.post("/api/v1/predict/video")
    def predict_video(req: VideoPredictRequest) -> dict[str, Any]:
        try:
            det_cfg = None
            if req.roi_tracking:
                det_cfg = DetectionTrackingConfig(
                    enabled=True,
                    detector_backend=req.detector_backend,
                    yolo_model=config.detection.yolo_model,
                    person_conf_threshold=config.detection.person_conf_threshold,
                    device="cuda" if "cuda" in runner.device_label else "cpu",
                )
            predictor = VideoPredictor(
                runner=runner,
                config=config,
                detection_config=det_cfg,
            )
            result = predictor.predict_video(
                video_path=req.video_path,
                window_duration_sec=req.window_duration_sec,
                stride_sec=req.stride_sec,
                confidence_threshold=req.confidence_threshold,
            )
            return result.to_dict()
        except BehaviorDetectionError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/v1/cameras")
    def list_cameras() -> dict[str, Any]:
        cams = [c.to_dict() for c in cam_manager.list_cameras()]
        return {"count": len(cams), "max_cameras": cam_manager.max_cameras, "cameras": cams}

    @app.post("/api/v1/cameras", status_code=201)
    def add_camera(req: CameraCreateRequest) -> dict[str, Any]:
        try:
            spec = CameraSpec(
                camera_id=req.camera_id,
                source=req.source,
                nvdec_enabled=req.nvdec_enabled,
                roi_tracking_enabled=req.roi_tracking_enabled,
                detector_backend=req.detector_backend,
                inference_interval_sec=req.inference_interval_sec,
                clip_duration_sec=req.clip_duration_sec,
                confidence_threshold=req.confidence_threshold,
                smoothing_window=req.smoothing_window,
                min_consecutive_detections=req.min_consecutive_detections,
                event_cooldown_sec=req.event_cooldown_sec,
                pace_file_playback=req.pace_file_playback,
                loop_file=req.loop_file,
            )
            status = cam_manager.add_camera(spec)
            return status.to_dict()
        except BehaviorDetectionError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.delete("/api/v1/cameras/{camera_id}")
    def remove_camera(camera_id: str) -> dict[str, Any]:
        removed = cam_manager.remove_camera(camera_id)
        if not removed:
            raise HTTPException(status_code=404, detail=f"Camera '{camera_id}' not found.")
        return {"camera_id": camera_id, "removed": True}

    @app.get("/api/v1/events")
    def get_events(
        limit: int = 50,
        camera_id: str | None = None,
        label: str | None = None,
    ) -> dict[str, Any]:
        events = bus.recent_events(limit=limit, camera_id=camera_id, label=label)
        return {"count": len(events), "events": events}

    @app.websocket("/ws/v1/events")
    async def websocket_events(ws: WebSocket) -> None:
        await ws.accept()
        loop = asyncio.get_running_loop()
        q = bus.subscribe_async(loop)
        try:
            await ws.send_json(
                {
                    "type": "connected",
                    "backend": runner.backend_name,
                    "notice": PRIVACY_AND_SAFETY_NOTICE,
                }
            )
            while True:
                event = await q.get()
                await ws.send_json({"type": "behavior_event", "data": event})
        except WebSocketDisconnect:
            pass
        finally:
            bus.unsubscribe_async(q)

    return app
