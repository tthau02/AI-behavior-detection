"""CLI tool to benchmark and compare latency, throughput, params, and VRAM across ModelFactory architectures."""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from typing import Any

from _bootstrap import ensure_project_root_on_path

ensure_project_root_on_path()

import torch

from core.device import amp_autocast, collect_device_info, get_vram_stats, reset_peak_vram, resolve_device
from core.exceptions import BehaviorDetectionError
from core.logging import get_logger, setup_logging
import models  # noqa: F401  # Registers all architectures
from models.factory import ModelFactory
from utils.io import save_json_atomic

logger = get_logger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare latency, clips/sec, parameter count, and peak VRAM across video models on RTX 3070."
    )
    parser.add_argument(
        "--models",
        type=str,
        nargs="+",
        default=None,
        help="Architectures to benchmark (default: all registered models in ModelFactory).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Target device ('cuda', 'cuda:0', or 'cpu').",
    )
    parser.add_argument(
        "--num-classes",
        type=int,
        default=2,
        help="Number of behavior classes.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=1,
        help="Batch size for comparison benchmark.",
    )
    parser.add_argument(
        "--num-frames",
        type=int,
        default=16,
        help="Clip frames (T).",
    )
    parser.add_argument(
        "--image-size",
        type=int,
        default=112,
        help="Spatial size (H=W).",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=5,
        help="Warmup iterations per model.",
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=20,
        help="Timed iterations per model.",
    )
    parser.add_argument(
        "--no-amp",
        action="store_true",
        help="Disable FP16 AMP on CUDA.",
    )
    parser.add_argument(
        "--output-json",
        type=str,
        default="outputs/logs/model_comparison.json",
        help="Path to write JSON comparison report.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    setup_logging(log_to_file=False)
    try:
        device = resolve_device(args.device)
        hw = collect_device_info(args.device)
        targets = args.models or ModelFactory.available_models()
        amp_enabled = (not args.no_amp) and device.type == "cuda"

        rows: list[dict[str, Any]] = []
        for arch in targets:
            try:
                model = ModelFactory.create(
                    architecture=arch,
                    num_classes=args.num_classes,
                    pretrained=False,
                ).to(device)
                model.eval()
                params_m = round(model.parameter_summary()["total_params"] / 1e6, 2)

                x = torch.randn(
                    args.batch_size,
                    3,
                    args.num_frames,
                    args.image_size,
                    args.image_size,
                    device=device,
                )
                reset_peak_vram(device)
                with torch.inference_mode():
                    for _ in range(max(1, args.warmup)):
                        with amp_autocast(device=device, enabled=amp_enabled, dtype_name="float16"):
                            _ = model(x)
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)

                    latencies: list[float] = []
                    for _ in range(max(1, args.runs)):
                        t0 = time.perf_counter()
                        with amp_autocast(device=device, enabled=amp_enabled, dtype_name="float16"):
                            _ = model(x)
                        if device.type == "cuda":
                            torch.cuda.synchronize(device)
                        latencies.append((time.perf_counter() - t0) * 1000.0)

                vram = get_vram_stats(device)
                mean_ms = sum(latencies) / len(latencies)
                lat_sorted = sorted(latencies)
                p95_ms = lat_sorted[min(len(lat_sorted) - 1, int(0.95 * len(lat_sorted)))]
                rows.append(
                    {
                        "architecture": arch,
                        "status": "ok",
                        "params_millions": params_m,
                        "mean_latency_ms": round(mean_ms, 3),
                        "p95_latency_ms": round(p95_ms, 3),
                        "clips_per_sec": round((args.batch_size * 1000.0) / max(1e-6, mean_ms), 2),
                        "peak_vram_mb": vram["peak_allocated_mb"],
                    }
                )
                del model, x
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()
            except Exception as exc:
                rows.append({"architecture": arch, "status": f"error: {exc}"})

        report = {
            "hardware": hw.to_dict(),
            "input_shape": [args.batch_size, 3, args.num_frames, args.image_size, args.image_size],
            "amp_enabled": amp_enabled,
            "note": (
                "Forward-pass architecture trade-off benchmark on synthetic tensors. "
                "Accuracy trade-off must be measured after training on your real dataset."
            ),
            "results": rows,
        }
        out_path = save_json_atomic(report, args.output_json)

        print("\n=== ModelFactory Architecture Trade-Off Comparison ===")
        print(f"{'Architecture':<15} | {'Params(M)':>9} | {'Mean(ms)':>9} | {'P95(ms)':>8} | {'Clips/s':>8} | {'PeakVRAM(MB)':>12}")
        print("-" * 76)
        for r in rows:
            if r["status"] == "ok":
                print(
                    f"{r['architecture']:<15} | {r['params_millions']:>9.2f} | "
                    f"{r['mean_latency_ms']:>9.2f} | {r['p95_latency_ms']:>8.2f} | "
                    f"{r['clips_per_sec']:>8.1f} | {r['peak_vram_mb']:>12.1f}"
                )
            else:
                print(f"{r['architecture']:<15} | {r['status']}")
        print(f"\nSaved comparison report: {out_path}")
        return 0
    except BehaviorDetectionError as exc:
        logger.error("Model comparison failed: %s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
