"""Data management, manifest, video I/O, preprocessing, and DataLoader modules."""

from data.dataset import VideoBehaviorDataset, create_dataloader, create_split_dataloaders
from data.manager import DatasetManager
from data.manifest import ClassMapping, DatasetManifest, VideoRecord
from data.transforms import VideoPreprocessor, build_video_transform
from data.video_io import (
    VideoMetadata,
    compute_sliding_windows,
    iter_sliding_window_clips,
    probe_video,
    read_video_clip,
    sample_frame_indices,
)

__all__ = [
    "ClassMapping",
    "DatasetManager",
    "DatasetManifest",
    "VideoBehaviorDataset",
    "VideoMetadata",
    "VideoPreprocessor",
    "VideoRecord",
    "build_video_transform",
    "compute_sliding_windows",
    "create_dataloader",
    "create_split_dataloaders",
    "iter_sliding_window_clips",
    "probe_video",
    "read_video_clip",
    "sample_frame_indices",
]
