"""Phase 2 integration services: EventBus, MultiCameraOrchestrator, FastAPI REST/WS, and gRPC."""

from services.api import create_app
from services.camera_manager import CameraRuntimeStatus, CameraSpec, MultiCameraOrchestrator
from services.event_bus import (
    CompositeEventPublisher,
    EventPublisher,
    FileJSONLQueuePublisher,
    InMemoryEventBus,
    WebhookEventPublisher,
)
from services.grpc_service import BehaviorDetectionGrpcClient, BehaviorDetectionGrpcServer
from services.training_dashboard import collect_training_state, create_training_dashboard_app

__all__ = [
    "BehaviorDetectionGrpcClient",
    "BehaviorDetectionGrpcServer",
    "CameraRuntimeStatus",
    "CameraSpec",
    "CompositeEventPublisher",
    "EventPublisher",
    "FileJSONLQueuePublisher",
    "InMemoryEventBus",
    "MultiCameraOrchestrator",
    "WebhookEventPublisher",
    "collect_training_state",
    "create_app",
    "create_training_dashboard_app",
]
