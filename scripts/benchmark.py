"""CLI tool to benchmark real local inference latency, throughput, and VRAM on current hardware."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

from _bootstrap import ensure_project_root_on_path

ensure_project_root_on_path()

import numpy as np
import torch

from core.device import (
    amp_autocast,
    collect_device_info,
    get_vram_stats,
    reset_peak_vram,
    resolve_device,
)
from core.exceptions import BehaviorDetectionError
from core.logging import get_logger, setup_logging
from models.checkpoint import load_model_for_inference
from utils.io import save_json_atomic

logger = get_logger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark local PyTorch (and optional ONNX Runtime) video inference performance."
    )
    parser.add_argument(
        "--weights",
        type=str,
        required=True,
        help="Path to local checkpoint (.pth).",
    )
    parser.add_argument(
        "--onnx",
        type=str,
        default=None,
        help="Optional path to exported .onnx file to benchmark with ONNX Runtime CPU.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Target device ('cuda', 'cuda:0', or 'cpu').",
    )
    parser.add_argument(
        "--batch-sizes",
        type=int,
        nargs="+",
        default=[1, 2, 4],
        help="Batch sizes to benchmark.",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=5,
        help="Number of warmup iterations per batch size.",
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=20,
        help="Number of timed iterations per batch size.",
    )
    parser.add_argument(
        "--no-amp",
        action="store_true",
        help="Disable FP16 AMP during CUDA benchmarking.",
    )
    parser.add_argument(
        "--output-json",
        type=str,
        default="outputs/logs/benchmark_report.json",
        help="Path to save benchmark report JSON.",
    )
    return parser.parse_args()


def benchmark_pytorch(
    checkpoint_path: str | Path,
    device_str: str,
    batch_sizes: list[int],
    warmup: int,
    runs: int,
    amp_enabled: bool,
) -> dict[str, Any]:
    device = resolve_device(device_str)
    bundle = load_model_for_inference(checkpoint_path, device=device)
    prep = bundle.preprocessor.preprocessing
    results: list[dict[str, Any]] = []

    with torch.inference_mode():
        for bs in batch_sizes:
            x = torch.randn(
                bs,
                prep.channels,
                prep.num_frames,
                prep.image_size,
                prep.image_size,
                device=device,
            )
            reset_peak_vram(device)

            for _ in range(max(1, warmup)):
                with amp_autocast(device=device, enabled=amp_enabled, dtype_name="float16"):
                    _ = bundle.model(x)
            if device.type == "cuda":
                torch.cuda.synchronize(device)

            latencies_ms: list[float] = []
            for _ in range(max(1, runs)):
                t0 = time.perf_counter()
                with amp_autocast(device=device, enabled=amp_enabled, dtype_name="float16"):
                    _ = bundle.model(x)
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                latencies_ms.append((time.perf_counter() - t0) * 1000.0)

            vram = get_vram_stats(device)
            mean_ms = float(np.mean(latencies_ms))
            p50_ms = float(np.percentile(latencies_ms, 50))
            p95_ms = float(np.percentile(latencies_ms, 95))
            clips_per_sec = (bs * 1000.0) / max(1e-6, mean_ms)

            results.append(
                {
                    "batch_size": bs,
                    "input_shape": list(x.shape),
                    "amp_enabled": bool(amp_enabled and device.type == "cuda"),
                    "mean_latency_ms": round(mean_ms, 3),
                    "p50_latency_ms": round(p50_ms, 3),
                    "p95_latency_ms": round(p95_ms, 3),
                    "clips_per_second": round(clips_per_sec, 2),
                    "peak_allocated_vram_mb": vram["peak_allocated_mb"],
                    "reserved_vram_mb": vram["reserved_mb"],
                }
            )
            del x

    return {
        "backend": "pytorch",
        "device": str(device),
        "architecture": bundle.model.architecture_name,
        "measurements": results,
    }


def benchmark_onnx(
    onnx_path: str | Path,
    input_shape_b1: list[int],
    batch_sizes: list[int],
    warmup: int,
    runs: int,
    use_cuda: bool = False,
) -> dict[str, Any]:
    from inference.accelerators import configure_windows_cuda_dlls

    if use_cuda:
        configure_windows_cuda_dlls()
    import onnxruntime as ort

    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if use_cuda else ["CPUExecutionProvider"]
    session = ort.InferenceSession(str(onnx_path), providers=providers)
    active = session.get_providers()
    in_name = session.get_inputs()[0].name
    out_name = session.get_outputs()[0].name
    results: list[dict[str, Any]] = []

    for bs in batch_sizes:
        shape = [bs, *input_shape_b1[1:]]
        x = np.random.randn(*shape).astype(np.float32)
        for _ in range(max(1, warmup)):
            _ = session.run([out_name], {in_name: x})
        latencies_ms: list[float] = []
        for _ in range(max(1, runs)):
            t0 = time.perf_counter()
            _ = session.run([out_name], {in_name: x})
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        mean_ms = float(np.mean(latencies_ms))
        results.append(
            {
                "batch_size": bs,
                "input_shape": shape,
                "mean_latency_ms": round(mean_ms, 3),
                "p50_latency_ms": round(float(np.percentile(latencies_ms, 50)), 3),
                "p95_latency_ms": round(float(np.percentile(latencies_ms, 95)), 3),
                "clips_per_second": round((bs * 1000.0) / max(1e-6, mean_ms), 2),
            }
        )
    return {
        "backend": "onnxruntime_cuda" if "CUDAExecutionProvider" in active else "onnxruntime_cpu",
        "active_providers": active,
        "onnx_path": str(Path(onnx_path).resolve()),
        "measurements": results,
    }


def main() -> int:
    args = parse_args()
    setup_logging(log_to_file=False)
    try:
        device_info = collect_device_info(args.device)
        pt_report = benchmark_pytorch(
            checkpoint_path=args.weights,
            device_str=args.device,
            batch_sizes=args.batch_sizes,
            warmup=args.warmup,
            runs=args.runs,
            amp_enabled=not args.no_amp,
        )
        full_report: dict[str, Any] = {
            "note": (
                "Measured inference-only forward pass latency on synthetic input tensors. "
                "End-to-end multi-camera capacity also depends on decoding, I/O, and CPU load."
            ),
            "hardware": device_info.to_dict(),
            "pytorch": pt_report,
        }
        if args.onnx is not None:
            b1_shape = pt_report["measurements"][0]["input_shape"]
            full_report["onnxruntime_cpu"] = benchmark_onnx(
                onnx_path=args.onnx,
                input_shape_b1=b1_shape,
                batch_sizes=args.batch_sizes,
                warmup=args.warmup,
                runs=args.runs,
                use_cuda=False,
            )
            if args.device.startswith("cuda"):
                try:
                    full_report["onnxruntime_cuda"] = benchmark_onnx(
                        onnx_path=args.onnx,
                        input_shape_b1=b1_shape,
                        batch_sizes=args.batch_sizes,
                        warmup=args.warmup,
                        runs=args.runs,
                        use_cuda=True,
                    )
                except Exception as exc:
                    full_report["onnxruntime_cuda"] = {"error": str(exc)}

        out_path = save_json_atomic(full_report, args.output_json)
        print("\n=== Local Inference Benchmark ===")
        print(json.dumps(full_report["pytorch"], indent=2))
        if "onnxruntime_cuda" in full_report:
            print(json.dumps(full_report["onnxruntime_cuda"], indent=2))
        if "onnxruntime_cpu" in full_report:
            print(json.dumps(full_report["onnxruntime_cpu"], indent=2))
        print(f"\nSaved benchmark report: {out_path}")
        return 0
    except BehaviorDetectionError as exc:
        logger.error("Benchmark failed: %s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
