"""Configuration schema, YAML loading with inheritance, validation, and serialization."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml

from core.constants import (
    DEFAULT_UNCERTAIN_LABEL,
    KINETICS400_MEAN,
    KINETICS400_STD,
    SUPPORTED_VIDEO_EXTENSIONS,
)
from core.exceptions import ConfigError


@dataclass
class PathsConfig:
    raw_data_dir: str = "datasets/raw"
    manifests_dir: str = "datasets/manifests"
    checkpoints_dir: str = "checkpoints"
    outputs_dir: str = "outputs"
    logs_dir: str = "outputs/logs"
    tensorboard_dir: str = "outputs/tensorboard"
    events_dir: str = "outputs/events"


@dataclass
class DatasetConfig:
    classes: list[str] = field(default_factory=lambda: ["normal", "fighting"])
    auto_discover_classes: bool = False
    supported_extensions: list[str] = field(default_factory=lambda: list(SUPPORTED_VIDEO_EXTENSIONS))
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    seed: int = 42
    metadata_file: str | None = None
    source_group_regex: str | None = r"^(?P<group>.+?)(?:__(?:clip|seg|part)?_?|_(?:clip|seg|part)_?)\d+$"
    imbalance_warn_ratio: float = 2.0
    deduplicate_by_hash: bool = True
    skip_corrupted_on_load: bool = True


@dataclass
class PreprocessingConfig:
    num_frames: int = 16
    image_size: int = 112
    resize_short_side: int = 128
    channels: int = 3
    clip_duration_sec: float = 2.0
    pad_mode: str = "repeat_last"
    mean: list[float] = field(default_factory=lambda: list(KINETICS400_MEAN))
    std: list[float] = field(default_factory=lambda: list(KINETICS400_STD))
    sampling_strategy: str = "uniform"


@dataclass
class AugmentationConfig:
    enabled: bool = True
    random_horizontal_flip_prob: float = 0.5
    random_crop_scale_min: float = 0.8
    random_crop_scale_max: float = 1.0
    random_zoom_out_prob: float = 0.0
    random_zoom_out_scale_min: float = 0.45
    random_zoom_out_scale_max: float = 0.85
    color_jitter_enabled: bool = True
    brightness: float = 0.15
    contrast: float = 0.15
    saturation: float = 0.15
    temporal_jitter: bool = True


@dataclass
class ModelConfig:
    architecture: str = "r3d_18"
    version: str = "1.0.0"
    pretrained: bool = True
    dropout: float = 0.2
    freeze_backbone: bool = False
    unfreeze_layers: list[str] = field(default_factory=list)


@dataclass
class TrainingConfig:
    device: str = "cuda"
    epochs: int = 30
    batch_size: int = 4
    grad_accum_steps: int = 4
    learning_rate: float = 0.0001
    weight_decay: float = 0.01
    optimizer: str = "adamw"
    loss: str = "cross_entropy"
    use_class_weights: bool = False
    label_smoothing: float = 0.0
    amp_enabled: bool = True
    amp_dtype: str = "float16"
    grad_clip_norm: float | None = 1.0
    scheduler: str = "cosine"
    warmup_epochs: int = 2
    min_lr: float = 1e-6
    early_stopping_patience: int = 7
    best_metric: str = "macro_f1"
    num_workers: int = 2
    pin_memory: bool = True
    persistent_workers: bool = True
    seed: int = 42
    deterministic: bool = False
    save_epoch_checkpoints: bool = False
    epoch_checkpoint_interval: int = 5
    auto_retry_on_oom: bool = False
    oom_fallback_batch_sizes: list[int] = field(default_factory=lambda: [2, 1])
    smoke_test_batches: int = 0


@dataclass
class EvaluationConfig:
    split: str = "test"
    batch_size: int = 4
    num_workers: int = 2
    alert_class: str = "fighting"
    output_dir: str = "outputs/evaluation"
    amp_enabled: bool = True


@dataclass
class InferenceConfig:
    device: str = "cuda"
    window_duration_sec: float = 2.0
    stride_sec: float = 1.0
    confidence_threshold: float = 0.65
    uncertain_label: str = DEFAULT_UNCERTAIN_LABEL
    batch_size: int = 4
    amp_enabled: bool = True


@dataclass
class RealtimeConfig:
    device: str = "cuda"
    clip_duration_sec: float = 2.0
    buffer_duration_sec: float = 4.0
    max_buffer_frames: int = 180
    inference_interval_sec: float = 0.5
    confidence_threshold: float = 0.65
    uncertain_label: str = DEFAULT_UNCERTAIN_LABEL
    smoothing_window: int = 3
    smoothing_method: str = "prob_average"
    ema_alpha: float = 0.60
    min_consecutive_detections: int = 2
    fighting_pose_min_model_score: float = 0.0
    fighting_uncorroborated_min_model_score: float = 0.0
    shoplifting_confirmation_windows: int = 2
    shoplifting_reach_timeout_sec: float = 3.0
    shoplifting_evidence_timeout_sec: float = 2.0
    shoplifting_reach_lookback_sec: float = 0.75
    shoplifting_min_arm_extension_ratio: float = 0.10
    shoplifting_min_tuck_sec: float = 0.18
    shoplifting_pose_sample_interval_sec: float = 0.24
    shoplifting_pose_backfill_sec: float = 1.6
    shoplifting_pose_samples_per_cycle: int = 4
    warning_zone_presence_sec: float = 0.0
    warning_zone_interval_sec: float = 0.1
    warning_zone_backfill_sec: float = 0.30
    warning_zone_samples_per_cycle: int = 2
    warning_zone_rearm_sec: float = 1.2
    warning_zone_occlusion_grace_sec: float = 15.0
    warning_zone_min_conf: float = 0.0
    warning_zone_verifier_model: str | None = None
    warning_zone_verifier_min_conf: float = 0.25
    warning_zone_snapshot_zoom: float = 1.3
    event_cooldown_sec: float = 10.0
    alert_classes: list[str] = field(default_factory=lambda: ["fighting"])
    save_event_clips: bool = False
    event_clip_fps: float = 15.0
    reconnect_delay_sec: float = 2.0
    max_reconnect_delay_sec: float = 30.0
    use_ffmpeg_backend: bool = False
    display_window: bool = True
    window_title: str = "AI Behavior Detection - Realtime"
    amp_enabled: bool = True
    async_inference: bool = False
    motion_gate_threshold: float = 0.0
    cpu_threads: int | None = None


@dataclass
class ONNXConfig:
    opset_version: int = 18
    dynamic_batch: bool = True
    atol: float = 1e-3
    rtol: float = 1e-3
    output_path: str = "checkpoints/exported/r3d18_behavior.onnx"
    verify_batch_sizes: list[int] = field(default_factory=lambda: [1, 2])


@dataclass
class LoggingConfig:
    level: str = "INFO"
    log_to_file: bool = True
    log_filename: str = "behavior_detection.log"
    tensorboard_enabled: bool = True


@dataclass
class CalibrationConfig:
    enabled: bool = True
    split: str = "val"
    alert_class: str = "fighting"
    max_fpr: float = 0.05
    min_threshold: float = 0.10
    max_threshold: float = 0.98
    threshold_step: float = 0.01
    num_bins: int = 10
    optimize_metric: str = "f1_with_max_fpr"
    lr: float = 0.05
    max_iter: int = 200
    output_dir: str = "outputs/calibration"


@dataclass
class DetectionTrackingConfig:
    enabled: bool = False
    detector_backend: str = "yolo"
    yolo_model: str = "yolo11n.pt"
    person_conf_threshold: float = 0.35
    person_iou_threshold: float = 0.45
    pose_filter_enabled: bool = True
    pose_min_unverified_conf: float = 0.48
    device: str = "cuda"
    detect_stride: int = 1
    tracker_high_thresh: float = 0.50
    tracker_low_thresh: float = 0.10
    tracker_match_iou: float = 0.30
    tracker_max_age: int = 30
    interaction_expand_ratio: float = 0.25
    interaction_distance_ratio: float = 0.60
    min_cluster_persons: int = 1
    max_rois_per_window: int = 4
    min_roi_size: int = 48


@dataclass
class AccelerationConfig:
    backend: str = "pytorch"
    onnx_path: str | None = None
    tensorrt_engine_path: str | None = None
    fp16: bool = True
    nvdec_enabled: bool = False
    nvdec_hwaccel: str = "cuda"
    nvdec_codec: str = "auto"
    cpu_threads: int | None = None


@dataclass
class ServiceConfig:
    host: str = "127.0.0.1"
    port: int = 8000
    grpc_port: int = 50051
    cors_origins: list[str] = field(default_factory=lambda: ["http://localhost:4200", "http://127.0.0.1:4200"])
    max_cameras: int = 4
    queue_backend: str = "memory"
    queue_file_path: str = "outputs/events/event_queue.jsonl"
    webhook_url: str | None = None
    webhook_secret: str | None = None
    snapshot_dir: str = "outputs/events/snapshots"
    save_event_snapshots: bool = True
    cpu_threads: int = 0  # 0 = all logical processors for PyTorch CPU inference.
    api_title: str = "AI Behavior Detection Service (Phase 2)"


@dataclass
class AppConfig:
    project_name: str = "AI-Behavior-Detection"
    phase: str = "phase_1"
    paths: PathsConfig = field(default_factory=PathsConfig)
    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    preprocessing: PreprocessingConfig = field(default_factory=PreprocessingConfig)
    augmentation: AugmentationConfig = field(default_factory=AugmentationConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    inference: InferenceConfig = field(default_factory=InferenceConfig)
    realtime: RealtimeConfig = field(default_factory=RealtimeConfig)
    onnx: ONNXConfig = field(default_factory=ONNXConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    calibration: CalibrationConfig = field(default_factory=CalibrationConfig)
    detection: DetectionTrackingConfig = field(default_factory=DetectionTrackingConfig)
    acceleration: AccelerationConfig = field(default_factory=AccelerationConfig)
    service: ServiceConfig = field(default_factory=ServiceConfig)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AppConfig:
        if not isinstance(data, dict):
            raise ConfigError("Configuration root must be a YAML mapping (dict).")

        section_types: dict[str, type[Any]] = {
            "paths": PathsConfig,
            "dataset": DatasetConfig,
            "preprocessing": PreprocessingConfig,
            "augmentation": AugmentationConfig,
            "model": ModelConfig,
            "training": TrainingConfig,
            "evaluation": EvaluationConfig,
            "inference": InferenceConfig,
            "realtime": RealtimeConfig,
            "onnx": ONNXConfig,
            "logging": LoggingConfig,
            "calibration": CalibrationConfig,
            "detection": DetectionTrackingConfig,
            "acceleration": AccelerationConfig,
            "service": ServiceConfig,
        }

        top_allowed = {"project_name", "phase", *section_types.keys()}
        unknown_top = set(data.keys()) - top_allowed
        if unknown_top:
            raise ConfigError(f"Unknown top-level configuration section(s): {sorted(unknown_top)}")

        kwargs: dict[str, Any] = {}
        if "project_name" in data:
            kwargs["project_name"] = str(data["project_name"])
        if "phase" in data:
            kwargs["phase"] = str(data["phase"])

        for section_name, section_cls in section_types.items():
            raw_section = data.get(section_name)
            if raw_section is None:
                kwargs[section_name] = section_cls()
                continue
            if not isinstance(raw_section, dict):
                raise ConfigError(f"Configuration section '{section_name}' must be a mapping.")
            allowed_keys = {f.name for f in fields(section_cls)}
            unknown_keys = set(raw_section.keys()) - allowed_keys
            if unknown_keys:
                raise ConfigError(
                    f"Unknown key(s) in section '{section_name}': {sorted(unknown_keys)}"
                )
            kwargs[section_name] = section_cls(**raw_section)

        cfg = cls(**kwargs)
        cfg.validate()
        return cfg

    def validate(self) -> None:
        # Dataset ratios
        ratios = (self.dataset.train_ratio, self.dataset.val_ratio, self.dataset.test_ratio)
        if any(r <= 0.0 or r >= 1.0 for r in ratios):
            raise ConfigError(
                f"Dataset split ratios must each be in (0, 1). Got: {ratios}"
            )
        ratio_sum = sum(ratios)
        if abs(ratio_sum - 1.0) > 1e-5:
            raise ConfigError(
                f"Dataset split ratios must sum to 1.0. Got {ratios} (sum={ratio_sum:.6f})."
            )
        if not self.dataset.auto_discover_classes and len(self.dataset.classes) < 2:
            raise ConfigError(
                "At least 2 classes are required in dataset.classes unless auto_discover_classes=true."
            )

        # Preprocessing
        if self.preprocessing.num_frames < 1:
            raise ConfigError("preprocessing.num_frames must be >= 1.")
        if self.preprocessing.image_size < 16:
            raise ConfigError("preprocessing.image_size must be >= 16.")
        if self.preprocessing.channels != 3:
            raise ConfigError("preprocessing.channels must be 3 (RGB).")
        if self.preprocessing.clip_duration_sec <= 0:
            raise ConfigError("preprocessing.clip_duration_sec must be > 0.")
        if len(self.preprocessing.mean) != 3 or len(self.preprocessing.std) != 3:
            raise ConfigError("preprocessing.mean and std must each have length 3.")
        if any(s <= 0 for s in self.preprocessing.std):
            raise ConfigError("preprocessing.std values must be > 0.")
        if self.preprocessing.pad_mode not in ("repeat_last", "loop", "reflect"):
            raise ConfigError(
                f"Unsupported preprocessing.pad_mode '{self.preprocessing.pad_mode}'. "
                "Expected 'repeat_last', 'loop', or 'reflect'."
            )

        # Augmentation
        if not (0.0 <= self.augmentation.random_horizontal_flip_prob <= 1.0):
            raise ConfigError("augmentation.random_horizontal_flip_prob must be in [0, 1].")
        if not (0.1 <= self.augmentation.random_crop_scale_min <= self.augmentation.random_crop_scale_max <= 1.0):
            raise ConfigError(
                "augmentation crop scale bounds must satisfy 0.1 <= min <= max <= 1.0."
            )
        if not (0.0 <= self.augmentation.random_zoom_out_prob <= 1.0):
            raise ConfigError("augmentation.random_zoom_out_prob must be in [0, 1].")
        if not (0.2 <= self.augmentation.random_zoom_out_scale_min <= self.augmentation.random_zoom_out_scale_max <= 1.0):
            raise ConfigError(
                "augmentation zoom-out scale bounds must satisfy 0.2 <= min <= max <= 1.0."
            )

        # Training
        if self.training.epochs < 1:
            raise ConfigError("training.epochs must be >= 1.")
        if self.training.batch_size < 1:
            raise ConfigError("training.batch_size must be >= 1.")
        if self.training.grad_accum_steps < 1:
            raise ConfigError("training.grad_accum_steps must be >= 1.")
        if self.training.learning_rate <= 0:
            raise ConfigError("training.learning_rate must be > 0.")
        if self.training.num_workers < 0:
            raise ConfigError("training.num_workers must be >= 0.")
        if self.training.early_stopping_patience < 1:
            raise ConfigError("training.early_stopping_patience must be >= 1.")
        if self.training.optimizer.lower() not in ("adamw", "adam", "sgd"):
            raise ConfigError(f"Unsupported optimizer: '{self.training.optimizer}'.")
        if self.training.scheduler.lower() not in ("cosine", "step", "reduce_on_plateau", "none"):
            raise ConfigError(f"Unsupported scheduler: '{self.training.scheduler}'.")
        if self.training.grad_clip_norm is not None and self.training.grad_clip_norm <= 0:
            raise ConfigError("training.grad_clip_norm must be > 0 or null.")

        # Inference / Realtime
        if not (0.0 <= self.inference.confidence_threshold <= 1.0):
            raise ConfigError("inference.confidence_threshold must be in [0, 1].")
        if self.inference.window_duration_sec <= 0 or self.inference.stride_sec <= 0:
            raise ConfigError("inference window_duration_sec and stride_sec must be > 0.")
        if not (0.0 <= self.realtime.confidence_threshold <= 1.0):
            raise ConfigError("realtime.confidence_threshold must be in [0, 1].")
        if self.realtime.max_buffer_frames < self.preprocessing.num_frames:
            raise ConfigError(
                "realtime.max_buffer_frames must be >= preprocessing.num_frames."
            )
        if self.realtime.smoothing_window < 1:
            raise ConfigError("realtime.smoothing_window must be >= 1.")
        if self.realtime.smoothing_method not in ("prob_average", "majority_vote", "ema"):
            raise ConfigError(
                f"Unsupported realtime.smoothing_method '{self.realtime.smoothing_method}'."
            )
        if not (0.0 < self.realtime.ema_alpha <= 1.0):
            raise ConfigError("realtime.ema_alpha must be in (0, 1].")
        if self.realtime.motion_gate_threshold < 0.0:
            raise ConfigError("realtime.motion_gate_threshold must be >= 0.")
        if self.realtime.min_consecutive_detections < 1:
            raise ConfigError("realtime.min_consecutive_detections must be >= 1.")
        if not (0.0 <= self.realtime.fighting_pose_min_model_score <= 1.0):
            raise ConfigError("realtime.fighting_pose_min_model_score must be in [0, 1].")
        if not (0.0 <= self.realtime.fighting_uncorroborated_min_model_score <= 1.0):
            raise ConfigError("realtime.fighting_uncorroborated_min_model_score must be in [0, 1].")
        if self.realtime.shoplifting_confirmation_windows < 2:
            raise ConfigError("realtime.shoplifting_confirmation_windows must be >= 2.")
        if self.realtime.shoplifting_reach_timeout_sec <= 0 or self.realtime.shoplifting_evidence_timeout_sec <= 0:
            raise ConfigError("Shoplifting evidence timeouts must be > 0.")
        if not (0.0 < self.realtime.shoplifting_min_tuck_sec < self.realtime.shoplifting_reach_lookback_sec):
            raise ConfigError("Shoplifting tuck duration must be positive and shorter than the reach lookback.")
        if not (0.0 < self.realtime.shoplifting_min_arm_extension_ratio <= 1.0):
            raise ConfigError("realtime.shoplifting_min_arm_extension_ratio must be in (0, 1].")
        if not (0 < self.realtime.shoplifting_pose_sample_interval_sec <= self.realtime.shoplifting_pose_backfill_sec):
            raise ConfigError("Shoplifting pose sample interval must be positive and fit in the backfill window.")
        if self.realtime.shoplifting_pose_samples_per_cycle < 1:
            raise ConfigError("realtime.shoplifting_pose_samples_per_cycle must be >= 1.")
        if not (0 <= self.realtime.warning_zone_presence_sec <= self.realtime.warning_zone_rearm_sec):
            raise ConfigError("Warning zone presence time must be nonnegative and at most the rearm time.")
        if self.realtime.warning_zone_rearm_sec <= 0:
            raise ConfigError("Warning zone rearm time must be positive.")
        if self.realtime.warning_zone_occlusion_grace_sec < 0:
            raise ConfigError("Warning zone occlusion grace time must be nonnegative.")
        if not (0.0 <= self.realtime.warning_zone_min_conf <= 1.0):
            raise ConfigError("realtime.warning_zone_min_conf must be in [0, 1].")
        if not (0.0 <= self.realtime.warning_zone_verifier_min_conf <= 1.0):
            raise ConfigError("realtime.warning_zone_verifier_min_conf must be in [0, 1].")
        if self.realtime.warning_zone_interval_sec <= 0:
            raise ConfigError("Warning zone tracking interval must be positive.")
        if not (self.realtime.warning_zone_backfill_sec > 0 and self.realtime.warning_zone_samples_per_cycle >= 1):
            raise ConfigError("Warning zone backfill time and sample count must be positive.")
        if self.realtime.warning_zone_snapshot_zoom < 1.0:
            raise ConfigError("realtime.warning_zone_snapshot_zoom must be >= 1.0.")
        if self.realtime.event_cooldown_sec < 0:
            raise ConfigError("realtime.event_cooldown_sec must be >= 0.")

        # Phase 2: Calibration
        if self.calibration.split == "test":
            raise ConfigError(
                "calibration.split MUST NOT be 'test' to prevent test-set leakage. Use 'val'."
            )
        if not (0.0 < self.calibration.max_fpr <= 1.0):
            raise ConfigError("calibration.max_fpr must be in (0, 1].")
        if not (0.0 < self.calibration.min_threshold < self.calibration.max_threshold < 1.0):
            raise ConfigError("calibration thresholds must satisfy 0 < min < max < 1.")

        # Phase 2: Detection & Tracking
        if self.detection.detector_backend not in ("yolo", "motion_fallback"):
            raise ConfigError(
                f"Unsupported detection.detector_backend '{self.detection.detector_backend}'."
            )
        if not (0.0 < self.detection.person_conf_threshold <= 1.0):
            raise ConfigError("detection.person_conf_threshold must be in (0, 1].")
        if not (0.0 <= self.detection.pose_min_unverified_conf <= 1.0):
            raise ConfigError("detection.pose_min_unverified_conf must be in [0, 1].")
        if self.detection.max_rois_per_window < 1:
            raise ConfigError("detection.max_rois_per_window must be >= 1.")

        # Phase 2: Acceleration & Service
        if self.acceleration.backend not in ("pytorch", "onnx_cuda", "onnx_cpu", "tensorrt"):
            raise ConfigError(
                f"Unsupported acceleration.backend '{self.acceleration.backend}'."
            )
        if self.service.max_cameras < 1:
            raise ConfigError("service.max_cameras must be >= 1.")
        if self.service.cpu_threads < 0:
            raise ConfigError("service.cpu_threads must be 0 (auto) or a positive integer.")
        if self.service.queue_backend not in ("memory", "file_jsonl", "webhook"):
            raise ConfigError(f"Unsupported service.queue_backend '{self.service.queue_backend}'.")


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _load_yaml_with_inheritance(path: Path, seen: set[Path] | None = None) -> dict[str, Any]:
    resolved = path.resolve()
    if seen is None:
        seen = set()
    if resolved in seen:
        raise ConfigError(f"Circular _base_ configuration reference detected: {resolved}")
    seen.add(resolved)

    if not resolved.exists():
        raise ConfigError(f"Configuration file not found: {resolved}")

    try:
        with resolved.open("r", encoding="utf-8") as fh:
            raw = yaml.safe_load(fh)
    except yaml.YAMLError as exc:
        raise ConfigError(f"Failed to parse YAML file '{resolved}': {exc}") from exc

    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise ConfigError(f"Configuration file '{resolved}' must contain a YAML mapping.")

    base_ref = raw.pop("_base_", None)
    if base_ref is not None:
        base_path = Path(base_ref)
        if not base_path.is_absolute():
            base_path = (resolved.parent / base_path).resolve()
        base_data = _load_yaml_with_inheritance(base_path, seen=seen)
        return _deep_merge(base_data, raw)
    return raw


def load_config(config_path: str | Path) -> AppConfig:
    """Load and validate an AppConfig from YAML (with optional _base_ inheritance)."""
    raw_dict = _load_yaml_with_inheritance(Path(config_path))
    return AppConfig.from_dict(raw_dict)


def save_config(config: AppConfig, output_path: str | Path) -> Path:
    """Save an AppConfig to a YAML file."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        yaml.safe_dump(config.to_dict(), fh, sort_keys=False, allow_unicode=True)
    return out
