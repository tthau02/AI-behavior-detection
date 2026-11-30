"""Custom exception hierarchy for the AI Behavior Detection System."""

from __future__ import annotations


class BehaviorDetectionError(Exception):
    """Base exception for all domain errors in the system."""


class ConfigError(BehaviorDetectionError):
    """Raised when configuration loading or validation fails."""


class DeviceError(BehaviorDetectionError):
    """Base exception for compute device issues."""


class CUDAUnavailableError(DeviceError):
    """Raised when CUDA is explicitly requested but unavailable."""


class CUDAOutOfMemoryError(DeviceError):
    """Raised when GPU VRAM is exhausted during training or inference."""


class DatasetError(BehaviorDetectionError):
    """Raised for dataset structure, manifest, or splitting errors."""


class DataLeakageError(DatasetError):
    """Raised if post-split audit detects duplicate or source-group leakage."""


class CorruptedVideoError(DatasetError):
    """Raised when a video file cannot be opened or contains zero decodable frames."""


class ModelError(BehaviorDetectionError):
    """Raised for model registry, creation, or architecture errors."""


class CheckpointError(BehaviorDetectionError):
    """Raised when checkpoint saving, loading, or validation fails."""


class TrainingError(BehaviorDetectionError):
    """Raised when training cannot start or encounters an unrecoverable state."""


class InferenceError(BehaviorDetectionError):
    """Raised for offline or realtime inference failures."""


class StreamConnectionError(InferenceError):
    """Raised when a webcam, video file, or RTSP stream cannot be opened."""


class ONNXExportError(BehaviorDetectionError):
    """Raised when ONNX export, graph validation, or numerical parity fails."""


class CalibrationError(BehaviorDetectionError):
    """Raised when temperature scaling or threshold optimization fails."""


class TrackingError(BehaviorDetectionError):
    """Raised for person detection, ByteTrack, or ROI extraction failures."""


class TensorRTUnavailableError(DeviceError):
    """Raised when TensorRT FP16 export or execution is requested without TensorRT installed."""


class ServiceError(BehaviorDetectionError):
    """Raised for API, gRPC, message queue, or multi-camera orchestration errors."""
