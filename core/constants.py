"""Project-wide constants and immutable defaults."""

from __future__ import annotations

SUPPORTED_VIDEO_EXTENSIONS: tuple[str, ...] = (".mp4", ".avi", ".mov", ".mkv")

# Standard Kinetics-400 normalization constants matching torchvision R3D_18_Weights.KINETICS400_V1
KINETICS400_MEAN: tuple[float, float, float] = (0.43216, 0.394666, 0.37645)
KINETICS400_STD: tuple[float, float, float] = (0.22803, 0.22145, 0.216989)

CHECKPOINT_SCHEMA_VERSION: str = "1.0.0"
DEFAULT_UNCERTAIN_LABEL: str = "uncertain"
SHOPLIFTING_LABEL: str = "shoplifting"
WARNING_ZONE_LABEL: str = "person_in_warning_zone"
WARNING_ZONE_MODE: str = "warning_zone"

PRIVACY_AND_SAFETY_NOTICE: str = (
    "Behavior detection outputs are advisory signals only and must be verified by a "
    "human operator. Confidence scores are uncalibrated model softmax probabilities, "
    "not real-world detection accuracy."
)
