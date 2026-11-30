"""Reproducibility utilities: deterministic seeding and RNG state capture/restore."""

from __future__ import annotations

import os
import random
from typing import Any, Callable

import numpy as np
import torch


def seed_everything(seed: int, deterministic: bool = False) -> None:
    """Seed Python, NumPy, PyTorch CPU, and PyTorch CUDA RNGs."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    else:
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True


def capture_rng_states() -> dict[str, Any]:
    """Capture RNG states for exact resume training."""
    states: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        states["torch_cuda_all"] = torch.cuda.get_rng_state_all()
    return states


def restore_rng_states(states: dict[str, Any] | None) -> None:
    """Restore previously captured RNG states safely."""
    if not states:
        return
    if "python" in states and states["python"] is not None:
        random.setstate(states["python"])
    if "numpy" in states and states["numpy"] is not None:
        np.random.set_state(states["numpy"])
    if "torch_cpu" in states and states["torch_cpu"] is not None:
        cpu_state = states["torch_cpu"]
        if isinstance(cpu_state, torch.Tensor):
            torch.set_rng_state(cpu_state.cpu().to(torch.uint8))
    if (
        "torch_cuda_all" in states
        and states["torch_cuda_all"] is not None
        and torch.cuda.is_available()
    ):
        saved_cuda_states = states["torch_cuda_all"]
        if len(saved_cuda_states) == torch.cuda.device_count():
            normalized = [s.cpu().to(torch.uint8) for s in saved_cuda_states]
            torch.cuda.set_rng_state_all(normalized)


def make_worker_init_fn(base_seed: int) -> Callable[[int], None]:
    """Return a pickle-safe worker initializer for Windows multiprocessing DataLoader."""
    return _SeededWorkerInit(base_seed)


class _SeededWorkerInit:
    """Top-level callable class so Windows spawn multiprocessing can pickle it."""

    def __init__(self, base_seed: int) -> None:
        self.base_seed = base_seed

    def __call__(self, worker_id: int) -> None:
        worker_seed = (self.base_seed + worker_id) % (2**32)
        random.seed(worker_seed)
        np.random.seed(worker_seed)
        torch.manual_seed(worker_seed)
