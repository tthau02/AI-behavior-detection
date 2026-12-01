"""CLI launcher for Phase 2 FastAPI REST/WebSocket + optional gRPC & Multi-Camera service."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from _bootstrap import ensure_project_root_on_path

ensure_project_root_on_path()

from core.config import load_config
from core.device import configure_cpu_threads
from core.exceptions import BehaviorDetectionError
from core.logging import get_logger, setup_logging
from inference.accelerators import create_inference_runner
from services.api import create_app
from services.camera_manager import MultiCameraOrchestrator
from services.event_bus import (
    CompositeEventPublisher,
    EventPublisher,
    FileJSONLQueuePublisher,
    InMemoryEventBus,
    WebhookEventPublisher,
)
from services.grpc_service import BehaviorDetectionGrpcServer

logger = get_logger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Launch Phase 2 REST/WebSocket (and optional gRPC) Behavior Detection Service."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/phase2_rtx3070.yaml",
        help="Path to Phase 2 YAML configuration.",
    )
    parser.add_argument("--weights", type=str, default=None, help="PyTorch checkpoint (.pth).")
    parser.add_argument("--onnx", type=str, default=None, help="ONNX model (.onnx) for ORT backend.")
    parser.add_argument("--engine", type=str, default=None, help="TensorRT engine (.engine).")
    parser.add_argument(
        "--backend",
        type=str,
        default=None,
        choices=["pytorch", "onnx_cuda", "onnx_cpu", "tensorrt"],
        help="Override acceleration backend.",
    )
    parser.add_argument("--device", type=str, default=None, help="Override device ('cuda' or 'cpu').")
    parser.add_argument("--host", type=str, default=None, help="HTTP bind host.")
    parser.add_argument("--port", type=int, default=None, help="HTTP bind port.")
    parser.add_argument("--enable-grpc", action="store_true", help="Also launch gRPC server.")
    parser.add_argument("--grpc-port", type=int, default=None, help="gRPC bind port.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        config = load_config(args.config)
        setup_logging(
            level=config.logging.level,
            log_dir=config.paths.logs_dir,
            log_filename=config.logging.log_filename,
            log_to_file=config.logging.log_to_file,
        )

        backend = args.backend or config.acceleration.backend
        device = args.device or config.inference.device
        onnx_path = args.onnx or config.acceleration.onnx_path
        engine_path = args.engine or config.acceleration.tensorrt_engine_path

        if backend == "pytorch" and device.strip().lower() == "cpu":
            cpu_threads = configure_cpu_threads(config.service.cpu_threads)
            logger.info(
                "PyTorch CPU inference configured with %d intra-op threads",
                cpu_threads,
            )

        runner = create_inference_runner(
            backend=backend,
            checkpoint_path=args.weights,
            onnx_path=onnx_path,
            tensorrt_engine_path=engine_path,
            device=device,
            amp_enabled=config.acceleration.fp16,
        )

        bus = InMemoryEventBus()
        webhook_url = os.environ.get("AI_WEBHOOK_URL") or config.service.webhook_url
        webhook_secret = os.environ.get("AI_WEBHOOK_SECRET") or config.service.webhook_secret
        webhook_pub = WebhookEventPublisher(
            webhook_url=webhook_url,
            webhook_secret=webhook_secret,
        )
        extra_sinks: list[EventPublisher] = [webhook_pub]
        if config.service.queue_backend == "file_jsonl":
            extra_sinks.append(FileJSONLQueuePublisher(config.service.queue_file_path))

        publisher: EventPublisher = CompositeEventPublisher([bus, *extra_sinks])
        orchestrator = MultiCameraOrchestrator(runner=runner, config=config, publisher=publisher)

        grpc_server: BehaviorDetectionGrpcServer | None = None
        if args.enable_grpc:
            grpc_server = BehaviorDetectionGrpcServer(
                runner=runner,
                config=config,
                orchestrator=orchestrator,
                event_bus=bus,
                host=args.host or config.service.host,
                port=args.grpc_port or config.service.grpc_port,
            )
            grpc_server.start()

        app = create_app(
            runner=runner,
            config=config,
            event_bus=bus,
            orchestrator=orchestrator,
            webhook_publisher=webhook_pub,
        )

        import uvicorn

        host = args.host or config.service.host
        port = args.port or config.service.port
        logger.info("Starting FastAPI service on http://%s:%d (backend=%s)", host, port, runner.backend_name)
        try:
            uvicorn.run(app, host=host, port=port, log_level="info")
        finally:
            if grpc_server is not None:
                grpc_server.stop()
            orchestrator.stop_all()
            publisher.close()
            runner.close()
        return 0
    except BehaviorDetectionError as exc:
        logger.error("Service startup failed: %s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
