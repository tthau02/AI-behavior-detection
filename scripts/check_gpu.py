"""CLI tool to inspect GPU, NVIDIA CUDA, PyTorch, Torchvision, and VRAM health."""

from __future__ import annotations

import argparse
import json
import sys
import time

from _bootstrap import ensure_project_root_on_path

ensure_project_root_on_path()

import torch
import torchvision

from core.device import amp_autocast, collect_device_info, get_vram_stats, reset_peak_vram


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Check NVIDIA GPU, CUDA, PyTorch, Torchvision, and VRAM readiness."
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Target device to inspect ('auto', 'cuda', 'cuda:0', or 'cpu').",
    )
    parser.add_argument(
        "--require-cuda",
        action="store_true",
        help="Exit with code 1 if CUDA is unavailable.",
    )
    parser.add_argument(
        "--test-tensor-op",
        action="store_true",
        help="Run a quick 3D convolution + AMP FP16 verification on CUDA.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="output_json",
        help="Print hardware report as JSON.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    info = collect_device_info(args.device)
    payload = info.to_dict()
    payload["torchvision_version"] = torchvision.__version__

    op_check: dict[str, object] | None = None
    if args.test_tensor_op and info.cuda_available:
        dev = torch.device(info.resolved_device)
        reset_peak_vram(dev)
        t0 = time.perf_counter()
        with torch.inference_mode():
            x = torch.randn(2, 3, 16, 112, 112, device=dev)
            conv = torch.nn.Conv3d(3, 16, kernel_size=3, padding=1).to(dev)
            with amp_autocast(dev, enabled=True, dtype_name="float16"):
                y = conv(x)
            torch.cuda.synchronize(dev)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        vram = get_vram_stats(dev)
        op_check = {
            "passed": True,
            "output_shape": list(y.shape),
            "elapsed_ms": round(elapsed_ms, 2),
            "peak_allocated_vram_mb": vram["peak_allocated_mb"],
        }
        payload["cuda_op_check"] = op_check

    if args.output_json:
        print(json.dumps(payload, indent=2))
    else:
        print("=" * 68)
        print("AI Behavior Detection System - GPU & Environment Diagnostics")
        print("=" * 68)
        print(f"Platform            : {info.platform_info}")
        print(f"Python              : {info.python_version}")
        print(f"PyTorch             : {info.torch_version}")
        print(f"Torchvision         : {torchvision.__version__}")
        print(f"CUDA Built Version  : {info.cuda_version or 'NONE (CPU-only build!)'}")
        print(f"CUDA Available      : {info.cuda_available}")
        print(f"cuDNN Available     : {info.cudnn_available} (version={info.cudnn_version})")
        if info.cuda_available:
            print(f"GPU Count           : {info.gpu_count}")
            print(f"Active Device       : {info.resolved_device}")
            print(f"GPU Name            : {info.gpu_name} (Compute Capability {info.compute_capability})")
            print(f"Total VRAM          : {info.total_vram_mb:.1f} MB ({(info.total_vram_mb or 0)/1024:.2f} GB)")
            print(f"Allocated VRAM      : {info.allocated_vram_mb:.1f} MB")
            print(f"Reserved VRAM       : {info.reserved_vram_mb:.1f} MB")
            if op_check:
                print(
                    f"CUDA 3D-Conv FP16   : OK (shape={op_check['output_shape']}, "
                    f"time={op_check['elapsed_ms']} ms, peak_vram={op_check['peak_allocated_vram_mb']} MB)"
                )
        else:
            print("WARNING: CUDA is NOT available.")
            if info.cuda_version is None:
                print("  -> Detected CPU-only PyTorch! Reinstall with:")
                print("     pip install -r requirements-pytorch-cu126.txt")
            else:
                print("  -> Check 'nvidia-smi' and verify NVIDIA drivers on Windows.")
        print("=" * 68)

    if args.require_cuda and not info.cuda_available:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
