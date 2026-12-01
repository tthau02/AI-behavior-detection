"""Device management, strict CUDA enforcement, VRAM tracking, and AMP helpers."""

from __future__ import annotations

import os
import platform
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from typing import Any, ContextManager

import torch

from core.exceptions import CUDAUnavailableError, DeviceError


def configure_cpu_threads(requested_threads: int = 0) -> int:
    """Set PyTorch CPU parallelism before model execution.

    Zero uses all logical processors available to the process. Inter-op work is
    kept to one thread to avoid oversubscribing the intra-op worker pool.
    """
    if requested_threads < 0:
        raise DeviceError("CPU thread count must be 0 (auto) or a positive integer.")

    available = max(1, os.cpu_count() or 1)
    threads = available if requested_threads == 0 else min(requested_threads, available)
    torch.set_num_threads(threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        # PyTorch only allows this setting before parallel work has started.
        pass
    return threads


@dataclass(frozen=True)
class DeviceInfo:
    """Snapshot of compute device capabilities and current memory usage."""

    requested_device: str
    resolved_device: str
    cuda_available: bool
    torch_version: str
    cuda_version: str | None
    cudnn_available: bool
    cudnn_version: int | None
    gpu_count: int
    gpu_name: str | None
    compute_capability: str | None
    total_vram_mb: float | None
    allocated_vram_mb: float | None
    reserved_vram_mb: float | None
    peak_vram_mb: float | None
    python_version: str
    platform_info: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def resolve_device(requested_device: str = "cuda") -> torch.device:
    """Resolve requested device strictly without silent CUDA -> CPU fallback.

    Rules:
        - "cuda" or "cuda:<idx>": requires CUDA to be available; otherwise raises
          CUDAUnavailableError with actionable troubleshooting steps.
        - "cpu": explicitly selects CPU.
        - "auto": uses CUDA if available, else CPU (must be explicitly requested).
    """
    req = requested_device.strip().lower()
    if req == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if req == "cpu":
        return torch.device("cpu")

    if req == "cuda" or req.startswith("cuda:"):
        if not torch.cuda.is_available():
            cuda_build = torch.version.cuda
            if cuda_build is None:
                reason = (
                    "PyTorch hien tai la ban CPU-only (torch.version.cuda=None). "
                    "Hay cai lai PyTorch CUDA bang: "
                    "pip install -r requirements-pytorch-cu126.txt"
                )
            else:
                reason = (
                    f"PyTorch duoc build voi CUDA {cuda_build} nhung khong phat hien GPU/driver CUDA. "
                    "Kiem tra 'nvidia-smi' va cap nhat NVIDIA Driver tren Windows."
                )
            raise CUDAUnavailableError(
                f"CUDA was explicitly requested ('{requested_device}') but is unavailable. "
                f"Refusing to fall back silently to CPU. {reason}"
            )
        if req.startswith("cuda:"):
            try:
                index = int(req.split(":", 1)[1])
            except ValueError as exc:
                raise DeviceError(f"Invalid CUDA device specification: '{requested_device}'") from exc
            if index < 0 or index >= torch.cuda.device_count():
                raise DeviceError(
                    f"Requested CUDA device index {index}, but only "
                    f"{torch.cuda.device_count()} GPU(s) are available."
                )
            return torch.device(f"cuda:{index}")
        return torch.device("cuda:0")

    raise DeviceError(
        f"Unsupported device '{requested_device}'. Expected 'cuda', 'cuda:<idx>', 'cpu', or 'auto'."
    )


def get_vram_stats(device: torch.device) -> dict[str, float]:
    """Return current allocated, reserved, peak, and total VRAM in MB."""
    if device.type != "cuda" or not torch.cuda.is_available():
        return {
            "allocated_mb": 0.0,
            "reserved_mb": 0.0,
            "peak_allocated_mb": 0.0,
            "peak_reserved_mb": 0.0,
            "total_mb": 0.0,
        }
    idx = device.index if device.index is not None else torch.cuda.current_device()
    props = torch.cuda.get_device_properties(idx)
    mb = 1024.0 * 1024.0
    return {
        "allocated_mb": round(torch.cuda.memory_allocated(idx) / mb, 2),
        "reserved_mb": round(torch.cuda.memory_reserved(idx) / mb, 2),
        "peak_allocated_mb": round(torch.cuda.max_memory_allocated(idx) / mb, 2),
        "peak_reserved_mb": round(torch.cuda.max_memory_reserved(idx) / mb, 2),
        "total_mb": round(props.total_memory / mb, 2),
    }


def reset_peak_vram(device: torch.device) -> None:
    """Reset peak VRAM counters before an epoch or benchmark."""
    if device.type == "cuda" and torch.cuda.is_available():
        idx = device.index if device.index is not None else torch.cuda.current_device()
        torch.cuda.reset_peak_memory_stats(idx)


def collect_device_info(requested_device: str = "auto") -> DeviceInfo:
    """Collect detailed GPU/CUDA environment info without raising if CUDA is absent."""
    cuda_available = torch.cuda.is_available()
    gpu_count = torch.cuda.device_count() if cuda_available else 0
    gpu_name: str | None = None
    compute_capability: str | None = None
    total_vram_mb: float | None = None
    allocated_vram_mb: float | None = None
    reserved_vram_mb: float | None = None
    peak_vram_mb: float | None = None

    resolved_str = "cpu"
    if cuda_available and requested_device.lower() != "cpu":
        idx = 0
        if requested_device.lower().startswith("cuda:"):
            try:
                idx = int(requested_device.split(":", 1)[1])
            except ValueError:
                idx = 0
        if 0 <= idx < gpu_count:
            resolved_str = f"cuda:{idx}"
            props = torch.cuda.get_device_properties(idx)
            gpu_name = props.name
            compute_capability = f"{props.major}.{props.minor}"
            stats = get_vram_stats(torch.device(resolved_str))
            total_vram_mb = stats["total_mb"]
            allocated_vram_mb = stats["allocated_mb"]
            reserved_vram_mb = stats["reserved_mb"]
            peak_vram_mb = stats["peak_allocated_mb"]

    cudnn_available = bool(torch.backends.cudnn.is_available())
    cudnn_version = torch.backends.cudnn.version() if cudnn_available else None

    return DeviceInfo(
        requested_device=requested_device,
        resolved_device=resolved_str,
        cuda_available=cuda_available,
        torch_version=torch.__version__,
        cuda_version=torch.version.cuda,
        cudnn_available=cudnn_available,
        cudnn_version=cudnn_version,
        gpu_count=gpu_count,
        gpu_name=gpu_name,
        compute_capability=compute_capability,
        total_vram_mb=total_vram_mb,
        allocated_vram_mb=allocated_vram_mb,
        reserved_vram_mb=reserved_vram_mb,
        peak_vram_mb=peak_vram_mb,
        python_version=platform.python_version(),
        platform_info=f"{platform.system()} {platform.release()} ({platform.machine()})",
    )


def get_amp_dtype(dtype_name: str) -> torch.dtype:
    """Resolve AMP dtype string to torch.dtype."""
    normalized = dtype_name.strip().lower()
    if normalized in ("float16", "fp16"):
        return torch.float16
    if normalized in ("bfloat16", "bf16"):
        return torch.bfloat16
    if normalized in ("float32", "fp32"):
        return torch.float32
    raise DeviceError(f"Unsupported AMP dtype: '{dtype_name}'. Use 'float16' or 'bfloat16'.")


def amp_autocast(
    device: torch.device,
    enabled: bool = True,
    dtype_name: str = "float16",
) -> ContextManager[Any]:
    """Return a PyTorch 2.x compatible autocast context manager.

    AMP FP16 is enabled only on CUDA devices; on CPU it safely returns a no-op context.
    """
    if not enabled or device.type != "cuda":
        return nullcontext()
    return torch.amp.autocast(device_type="cuda", dtype=get_amp_dtype(dtype_name), enabled=True)


def create_grad_scaler(
    device: torch.device,
    enabled: bool = True,
    dtype_name: str = "float16",
) -> torch.amp.GradScaler:
    """Create a PyTorch 2.x compatible GradScaler.

    GradScaler is enabled only for CUDA FP16 training.
    """
    use_scaler = bool(enabled and device.type == "cuda" and get_amp_dtype(dtype_name) == torch.float16)
    return torch.amp.GradScaler("cuda" if device.type == "cuda" else "cpu", enabled=use_scaler)
