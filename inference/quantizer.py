"""ONNX INT8 quantization (Static QDQ & Dynamic) with CPU parity & latency verification."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Sequence

import numpy as np

from core.exceptions import ONNXExportError
from core.logging import get_logger
from data.transforms import VideoPreprocessor
from data.video_io import read_video_clip
from utils.io import load_json, save_json_atomic

logger = get_logger(__name__)


@dataclass
class ONNXQuantizationResult:
    """Verified ONNX INT8 quantization summary with real file size, parity, and CPU latency."""

    source_onnx: Path
    quantized_onnx: Path
    metadata_path: Path
    mode: str
    source_size_mb: float
    quantized_size_mb: float
    compression_ratio: float
    fp32_cpu_mean_ms: float
    int8_cpu_mean_ms: float
    cpu_speedup: float
    argmax_agreement: float
    mean_cosine_similarity: float
    max_abs_diff: float
    mean_abs_diff: float

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["source_onnx"] = str(self.source_onnx)
        payload["quantized_onnx"] = str(self.quantized_onnx)
        payload["metadata_path"] = str(self.metadata_path)
        return payload


class _ClipCalibrationDataReader:
    """ONNX Runtime CalibrationDataReader supplying representative [1, C, T, H, W] clips."""

    def __init__(self, input_name: str, samples: Sequence[np.ndarray]) -> None:
        self.input_name = input_name
        self._samples = list(samples)
        self._iter: Iterator[np.ndarray] = iter(self._samples)

    def get_next(self) -> dict[str, np.ndarray] | None:
        try:
            arr = next(self._iter)
            return {self.input_name: np.ascontiguousarray(arr, dtype=np.float32)}
        except StopIteration:
            return None

    def rewind(self) -> None:
        self._iter = iter(self._samples)


def _collect_calibration_samples(
    input_shape: Sequence[int],
    metadata: dict[str, Any],
    video_paths: Sequence[str | Path] | None = None,
    num_samples: int = 16,
    seed: int = 42,
) -> list[np.ndarray]:
    samples: list[np.ndarray] = []
    if video_paths:
        preprocessor = VideoPreprocessor.from_metadata(metadata["preprocessing"], is_train=False)
        prep = preprocessor.preprocessing
        for vp in video_paths:
            if len(samples) >= num_samples:
                break
            try:
                clip = read_video_clip(
                    video_path=vp,
                    num_frames=prep.num_frames,
                    clip_duration_sec=prep.clip_duration_sec,
                    pad_mode=prep.pad_mode,
                    temporal_jitter=False,
                )
                tensor = preprocessor(clip).unsqueeze(0).numpy().astype(np.float32)
                samples.append(tensor)
            except Exception as exc:
                logger.warning("Skipping calibration video '%s': %s", vp, exc)

    if not samples:
        rng = np.random.default_rng(seed)
        shape = (1, int(input_shape[1]), int(input_shape[2]), int(input_shape[3]), int(input_shape[4]))
        for _ in range(max(4, min(num_samples, 12))):
            samples.append(rng.standard_normal(shape).astype(np.float32))
    return samples


def quantize_onnx_model(
    onnx_path: str | Path,
    output_path: str | Path | None = None,
    mode: str = "static_qdq",
    calibration_videos: Sequence[str | Path] | None = None,
    num_calibration_samples: int = 16,
    cpu_threads: int = 4,
    benchmark_runs: int = 8,
) -> ONNXQuantizationResult:
    """Quantize an exported FP32 ONNX model to INT8 for compact storage and fast CPU inference.

    Modes:
        - 'static_qdq' (recommended for 3D CNNs like R3D-18 & X3D-M): quantizes 3D Conv +
          Gemm/MatMul weights to INT8 (~4x smaller model size) using calibration clips.
        - 'dynamic': weight-only / dynamic INT8 quantization without calibration clips.
    """
    src = Path(onnx_path)
    if not src.exists():
        raise ONNXExportError(f"Source ONNX model not found: '{src}'")

    src_meta_path = src.with_suffix(".metadata.json")
    if not src_meta_path.exists():
        raise ONNXExportError(f"Companion metadata JSON not found: '{src_meta_path}'")
    metadata = load_json(src_meta_path)

    dst = Path(output_path) if output_path is not None else src.with_name(f"{src.stem}_int8.onnx")
    dst.parent.mkdir(parents=True, exist_ok=True)

    try:
        import onnxruntime as ort
        from onnxruntime.quantization import (
            CalibrationMethod,
            QuantFormat,
            QuantType,
            quantize_dynamic,
            quantize_static,
        )
        from onnxruntime.quantization.shape_inference import quant_pre_process
    except ImportError as exc:
        raise ONNXExportError(f"ONNX Runtime quantization tools unavailable: {exc}") from exc

    input_shape = metadata.get("input_shape_example", [1, 3, 16, 112, 112])
    input_name = str(metadata.get("input_name", "input"))

    # Pre-process ONNX graph for quantization shape inference when possible
    prep_path = dst.with_name(f"{dst.stem}.preproc.tmp.onnx")
    model_for_quant = src
    try:
        quant_pre_process(str(src), str(prep_path), skip_symbolic_shape=True)
        if prep_path.exists():
            model_for_quant = prep_path
    except Exception as exc:
        logger.debug("quant_pre_process skipped (%s); quantizing original graph directly.", exc)

    cal_samples = _collect_calibration_samples(
        input_shape=input_shape,
        metadata=metadata,
        video_paths=calibration_videos,
        num_samples=num_calibration_samples,
    )

    resolved_mode = mode.strip().lower()
    try:
        if resolved_mode in ("static", "static_qdq", "qdq"):
            reader = _ClipCalibrationDataReader(input_name=input_name, samples=cal_samples)
            quantize_static(
                model_input=str(model_for_quant),
                model_output=str(dst),
                calibration_data_reader=reader,
                quant_format=QuantFormat.QDQ,
                activation_type=QuantType.QUInt8,
                weight_type=QuantType.QInt8,
                calibrate_method=CalibrationMethod.MinMax,
                per_channel=False,
                op_types_to_quantize=["Conv", "MatMul", "Gemm"],
                extra_options={"ActivationSymmetric": False, "WeightSymmetric": True},
            )
            resolved_mode = "static_qdq"
        elif resolved_mode == "dynamic":
            quantize_dynamic(
                model_input=str(model_for_quant),
                model_output=str(dst),
                weight_type=QuantType.QUInt8,
                op_types_to_quantize=["MatMul", "Gemm"],
            )
        else:
            raise ONNXExportError(
                f"Unsupported quantization mode '{mode}'. Choose 'static_qdq' or 'dynamic'."
            )
    except ONNXExportError:
        raise
    except Exception as exc:
        raise ONNXExportError(f"ONNX INT8 quantization ({resolved_mode}) failed: {exc}") from exc
    finally:
        if prep_path.exists():
            prep_path.unlink(missing_ok=True)

    # Verify quantized model on CPU and measure real speedup + numerical similarity
    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = max(1, int(cpu_threads))
    sess_opts.inter_op_num_threads = 1
    sess_opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    fp32_sess = ort.InferenceSession(str(src), sess_options=sess_opts, providers=["CPUExecutionProvider"])
    int8_sess = ort.InferenceSession(str(dst), sess_options=sess_opts, providers=["CPUExecutionProvider"])

    in_name = fp32_sess.get_inputs()[0].name
    out_name = fp32_sess.get_outputs()[0].name

    eval_samples = cal_samples[: min(8, len(cal_samples))]
    agreements: list[float] = []
    cosines: list[float] = []
    max_diffs: list[float] = []
    mean_diffs: list[float] = []

    for x in eval_samples:
        y_fp32 = fp32_sess.run([out_name], {in_name: x})[0]
        y_int8 = int8_sess.run([out_name], {in_name: x})[0]
        agreements.append(float(np.argmax(y_fp32) == np.argmax(y_int8)))
        diff = np.abs(y_fp32 - y_int8)
        max_diffs.append(float(np.max(diff)))
        mean_diffs.append(float(np.mean(diff)))
        num = float(np.dot(y_fp32.ravel(), y_int8.ravel()))
        den = float(np.linalg.norm(y_fp32.ravel()) * np.linalg.norm(y_int8.ravel()))
        cosines.append(num / max(1e-12, den))

    # Timed CPU latency comparison (B=1)
    probe_x = eval_samples[0]
    for _ in range(2):
        _ = fp32_sess.run([out_name], {in_name: probe_x})
        _ = int8_sess.run([out_name], {in_name: probe_x})

    fp32_times: list[float] = []
    int8_times: list[float] = []
    for _ in range(max(3, int(benchmark_runs))):
        t0 = time.perf_counter()
        _ = fp32_sess.run([out_name], {in_name: probe_x})
        fp32_times.append((time.perf_counter() - t0) * 1000.0)

        t1 = time.perf_counter()
        _ = int8_sess.run([out_name], {in_name: probe_x})
        int8_times.append((time.perf_counter() - t1) * 1000.0)

    src_mb = round(src.stat().st_size / (1024.0 * 1024.0), 2)
    dst_mb = round(dst.stat().st_size / (1024.0 * 1024.0), 2)
    fp32_ms = round(float(np.mean(fp32_times)), 2)
    int8_ms = round(float(np.mean(int8_times)), 2)

    quant_report = {
        "quantized_at": datetime.now(timezone.utc).isoformat(),
        "mode": resolved_mode,
        "source_onnx": str(src.resolve()),
        "source_size_mb": src_mb,
        "quantized_size_mb": dst_mb,
        "compression_ratio": round(src_mb / max(0.01, dst_mb), 2),
        "calibration_samples_used": len(cal_samples),
        "used_real_videos": bool(calibration_videos),
        "fp32_cpu_mean_ms": fp32_ms,
        "int8_cpu_mean_ms": int8_ms,
        "cpu_speedup": round(fp32_ms / max(0.01, int8_ms), 2),
        "argmax_agreement": round(float(np.mean(agreements)), 4),
        "mean_cosine_similarity": round(float(np.mean(cosines)), 6),
        "max_abs_diff": round(float(np.max(max_diffs)), 6),
        "mean_abs_diff": round(float(np.mean(mean_diffs)), 6),
    }

    dst_meta_path = dst.with_suffix(".metadata.json")
    updated_meta = dict(metadata)
    updated_meta["onnx_path"] = str(dst.resolve())
    updated_meta["quantization"] = quant_report
    save_json_atomic(updated_meta, dst_meta_path)

    logger.info(
        "ONNX INT8 (%s) complete -> '%s' | %.1f MB -> %.1f MB (%.2fx smaller) | "
        "CPU %.1f ms -> %.1f ms (%.2fx) | argmax_agree=%.1f%% cos=%.4f",
        resolved_mode,
        dst.name,
        src_mb,
        dst_mb,
        quant_report["compression_ratio"],
        fp32_ms,
        int8_ms,
        quant_report["cpu_speedup"],
        quant_report["argmax_agreement"] * 100.0,
        quant_report["mean_cosine_similarity"],
    )

    return ONNXQuantizationResult(
        source_onnx=src,
        quantized_onnx=dst,
        metadata_path=dst_meta_path,
        mode=resolved_mode,
        source_size_mb=src_mb,
        quantized_size_mb=dst_mb,
        compression_ratio=quant_report["compression_ratio"],
        fp32_cpu_mean_ms=fp32_ms,
        int8_cpu_mean_ms=int8_ms,
        cpu_speedup=quant_report["cpu_speedup"],
        argmax_agreement=quant_report["argmax_agreement"],
        mean_cosine_similarity=quant_report["mean_cosine_similarity"],
        max_abs_diff=quant_report["max_abs_diff"],
        mean_abs_diff=quant_report["mean_abs_diff"],
    )
