"""FastAPI REST & WebSocket service for ASP.NET Core Backend and Angular Dashboard integration."""

from __future__ import annotations

import asyncio
import re
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, SecretStr, model_validator

from core.config import AppConfig, DetectionTrackingConfig
from core.constants import PRIVACY_AND_SAFETY_NOTICE, WARNING_ZONE_MODE
from core.device import collect_device_info
from core.exceptions import BehaviorDetectionError
from inference.accelerators import BaseInferenceRunner, check_tensorrt_availability
from inference.predictor import VideoPredictor
from inference.stream_reader import is_ffmpeg_nvdec_available
import models  # noqa: F401
from models.factory import ModelFactory
from services.camera_manager import CameraSpec, MultiCameraOrchestrator
from services.event_bus import (
    CompositeEventPublisher,
    EventPublisher,
    InMemoryEventBus,
    WebhookEventPublisher,
)
from tracking.warning_zone import MAX_WARNING_ZONE_POINTS, WarningPolygon, WarningZone, is_simple_warning_polygon


class VideoPredictRequest(BaseModel):
    video_path: str = Field(..., description="Local video file path accessible to the AI service.")
    window_duration_sec: float | None = None
    stride_sec: float | None = None
    confidence_threshold: float | None = None
    roi_tracking: bool = False
    detector_backend: str = Field(default="yolo", pattern="^(yolo|motion_fallback)$")


class CameraZoneRequest(BaseModel):
    x1: float = Field(ge=0.0, le=1.0)
    y1: float = Field(ge=0.0, le=1.0)
    x2: float = Field(ge=0.0, le=1.0)
    y2: float = Field(ge=0.0, le=1.0)

    @model_validator(mode="after")
    def validate_bounds(self) -> CameraZoneRequest:
        if self.x1 >= self.x2 or self.y1 >= self.y2:
            raise ValueError("Camera zone must have positive width and height.")
        return self

    def bounds(self) -> tuple[float, float, float, float]:
        return self.x1, self.y1, self.x2, self.y2


class CameraZonePointRequest(BaseModel):
    x: float = Field(ge=0.0, le=1.0)
    y: float = Field(ge=0.0, le=1.0)


class CameraWarningPolygonRequest(BaseModel):
    points: list[CameraZonePointRequest] = Field(min_length=3, max_length=MAX_WARNING_ZONE_POINTS)

    def vertices(self) -> WarningPolygon:
        return tuple((point.x, point.y) for point in self.points)

    @model_validator(mode="after")
    def validate_polygon(self) -> CameraWarningPolygonRequest:
        if not is_simple_warning_polygon(self.vertices()):
            raise ValueError("Warning zone vertices must enclose an area without crossing edges or duplicate points.")
        return self


class CameraCreateRequest(BaseModel):
    camera_id: str = Field(..., min_length=1, max_length=64)
    source: str | int = Field(..., description="Webcam index, local video path, or RTSP URL.")
    analysis_mode: str = Field(default="behavior", pattern=rf"^(person_tracking|behavior|{WARNING_ZONE_MODE})$")
    nvdec_enabled: bool = False
    roi_tracking_enabled: bool = False
    detector_backend: str = Field(default="yolo", pattern="^(yolo|motion_fallback)$")
    inference_interval_sec: float | None = Field(default=None, gt=0.05)
    clip_duration_sec: float = Field(default=2.0, gt=0.2)
    confidence_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    smoothing_window: int = Field(default=3, ge=1)
    min_consecutive_detections: int = Field(default=2, ge=1)
    event_cooldown_sec: float = Field(default=10.0, ge=0.0)
    alert_classes: list[str] | None = None
    pace_file_playback: bool = True
    loop_file: bool = False
    replace_if_exists: bool = False
    webhook_url: str | None = None
    shoplifting_zone: CameraZoneRequest | None = None
    require_shoplifting_zone: bool = False
    warning_zone: CameraWarningPolygonRequest | CameraZoneRequest | None = None
    preserve_full_frame: bool = False
    source_access_token: SecretStr | None = None

    @model_validator(mode="after")
    def validate_warning_zone(self) -> CameraCreateRequest:
        if self.analysis_mode == WARNING_ZONE_MODE and self.warning_zone is None:
            raise ValueError("Warning zone mode requires a configured zone.")
        if self.analysis_mode != "person_tracking" and self.warning_zone is not None and self.detector_backend != "yolo":
            raise ValueError("Warning zone detection requires YOLO person detection.")
        return self


class WebhookConfigRequest(BaseModel):
    webhook_url: str | None = Field(default=None, description="Target HTTP URL for behavior alert webhooks.")
    webhook_secret: str | None = None


def create_app(
    runner: BaseInferenceRunner,
    config: AppConfig,
    event_bus: InMemoryEventBus | None = None,
    extra_publishers: list[EventPublisher] | None = None,
    orchestrator: MultiCameraOrchestrator | None = None,
    webhook_publisher: WebhookEventPublisher | None = None,
) -> FastAPI:
    """Build FastAPI REST + WebSocket application wired to the shared inference runner."""
    bus = event_bus or InMemoryEventBus()
    webhook_pub = webhook_publisher or WebhookEventPublisher(
        webhook_url=config.service.webhook_url,
        webhook_secret=config.service.webhook_secret,
    )
    extra = list(extra_publishers or [])
    if webhook_pub not in extra:
        extra.append(webhook_pub)
    publisher: EventPublisher = CompositeEventPublisher([bus, *extra])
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
    app.state.webhook_publisher = webhook_pub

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

    @app.get("/api/v1/webhook")
    def get_webhook_config() -> dict[str, Any]:
        return webhook_pub.current_target()

    @app.post("/api/v1/webhook")
    def set_webhook_config(req: WebhookConfigRequest) -> dict[str, Any]:
        webhook_pub.configure(req.webhook_url, webhook_secret=req.webhook_secret)
        return webhook_pub.current_target()

    @app.post("/api/v1/cameras", status_code=201)
    def add_camera(req: CameraCreateRequest) -> dict[str, Any]:
        try:
            if req.webhook_url:
                webhook_pub.configure(req.webhook_url)
            warning_zone = req.warning_zone
            zone_geometry: WarningZone | None
            if isinstance(warning_zone, CameraWarningPolygonRequest):
                zone_geometry = warning_zone.vertices()
            else:
                zone_geometry = warning_zone.bounds() if warning_zone is not None else None
            spec = CameraSpec(
                camera_id=req.camera_id,
                source=req.source,
                analysis_mode=req.analysis_mode,
                nvdec_enabled=req.nvdec_enabled,
                roi_tracking_enabled=req.roi_tracking_enabled,
                detector_backend=req.detector_backend,
                inference_interval_sec=(
                    req.inference_interval_sec
                    if req.inference_interval_sec is not None
                    else config.realtime.inference_interval_sec
                ),
                clip_duration_sec=req.clip_duration_sec,
                confidence_threshold=req.confidence_threshold,
                smoothing_window=req.smoothing_window,
                min_consecutive_detections=req.min_consecutive_detections,
                event_cooldown_sec=req.event_cooldown_sec,
                alert_classes=req.alert_classes,
                pace_file_playback=req.pace_file_playback,
                loop_file=req.loop_file,
                shoplifting_zone=req.shoplifting_zone.bounds() if req.shoplifting_zone is not None else None,
                require_shoplifting_zone=req.require_shoplifting_zone,
                warning_zone=zone_geometry,
                preserve_full_frame=req.preserve_full_frame,
                source_access_token=(
                    req.source_access_token.get_secret_value() if req.source_access_token is not None else None
                ),
            )
            status = cam_manager.add_camera(spec, replace_if_exists=req.replace_if_exists)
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

    @app.delete("/api/v1/events")
    def clear_events() -> dict[str, Any]:
        """Xóa trắng toàn bộ sự kiện AI trong bộ nhớ, file hàng đợi và ảnh snapshot."""
        deleted_events = bus.clear()
        for pub in extra:
            clear_fn = getattr(pub, "clear", None)
            if callable(clear_fn):
                clear_fn()

        deleted_snapshots = 0
        snapshot_dir = Path(config.service.snapshot_dir)
        if snapshot_dir.exists() and snapshot_dir.is_dir():
            for file_path in snapshot_dir.iterdir():
                if file_path.is_file() and file_path.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                    try:
                        file_path.unlink()
                        deleted_snapshots += 1
                    except OSError:
                        pass

        return {
            "cleared": True,
            "deleted_events": deleted_events,
            "deleted_snapshots": deleted_snapshots,
        }

    @app.get("/api/v1/events/{event_id}/snapshot")
    def get_event_snapshot(event_id: str) -> FileResponse:
        if not re.fullmatch(r"[A-Za-z0-9_-]+", event_id):
            raise HTTPException(status_code=400, detail="Invalid event_id.")
        snap_path = Path(config.service.snapshot_dir) / f"{event_id}.jpg"
        if not snap_path.exists():
            raise HTTPException(status_code=404, detail=f"Snapshot for event '{event_id}' not found.")
        return FileResponse(path=str(snap_path), media_type="image/jpeg")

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
