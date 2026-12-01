"""Accelerated inference runners: PyTorch CUDA FP16, ONNX Runtime CUDA/CPU, and TensorRT FP16."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import numpy as np
import torch

from core.device import amp_autocast, resolve_device
from core.exceptions import (
    CUDAUnavailableError,
    InferenceError,
    TensorRTUnavailableError,
)
from core.logging import get_logger
from data.manifest import ClassMapping
from data.transforms import VideoPreprocessor
from models.checkpoint import load_model_for_inference
from utils.io import load_json

logger = get_logger(__name__)

_DLL_HANDLES: list[Any] = []


def configure_windows_cuda_dlls() -> list[str]:
    """Ensure PyTorch's bundled CUDA/cuDNN DLLs are discoverable by onnxruntime-gpu on Windows."""
    added: list[str] = []
    if sys.platform != "win32":
        return added

    torch_lib = Path(torch.__file__).resolve().parent / "lib"
    nvidia_root = Path(torch.__file__).resolve().parent.parent / "nvidia"
    candidate_dirs: list[Path] = []
    if torch_lib.exists():
        candidate_dirs.append(torch_lib)
    if nvidia_root.exists():
        for bin_dir in nvidia_root.glob("*/bin"):
            if bin_dir.is_dir():
                candidate_dirs.append(bin_dir)

    current_path = os.environ.get("PATH", "")
    for d in candidate_dirs:
        d_str = str(d)
        if hasattr(os, "add_dll_directory"):
            try:
                _DLL_HANDLES.append(os.add_dll_directory(d_str))
            except OSError:
                pass
        if d_str not in current_path:
            os.environ["PATH"] = d_str + os.pathsep + os.environ.get("PATH", "")
        added.append(d_str)

    try:
        import onnxruntime as ort

        if hasattr(ort, "preload_dlls"):
            ort.preload_dlls(cuda=True, cudnn=True, msvc=True)
    except Exception:
        pass
    return added


def softmax_with_temperature(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Apply temperature scaling and numerically stable softmax over last dimension."""
    t = float(temperature) if temperature > 0 else 1.0
    scaled = np.asarray(logits, dtype=np.float64) / t
    shifted = scaled - np.max(scaled, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return (exp / np.sum(exp, axis=-1, keepdims=True)).astype(np.float32)


def check_tensorrt_availability() -> dict[str, Any]:
    """Honestly report whether TensorRT Python API or trtexec CLI is available on this host."""
    trt_version: str | None = None
    has_python_trt = False
    try:
        import tensorrt as trt  # type: ignore[import-not-found]

        has_python_trt = True
        trt_version = getattr(trt, "__version__", "unknown")
    except ImportError:
        pass

    trtexec_path = shutil.which("trtexec")
    return {
        "tensorrt_python_available": has_python_trt,
        "tensorrt_version": trt_version,
        "trtexec_path": trtexec_path,
        "available": bool(has_python_trt or trtexec_path),
    }


def export_onnx_to_tensorrt(
    onnx_path: str | Path,
    engine_path: str | Path,
    fp16: bool = True,
    min_batch: int = 1,
    opt_batch: int = 2,
    max_batch: int = 8,
    num_frames: int = 16,
    image_size: int = 112,
    workspace_mb: int = 2048,
) -> dict[str, Any]:
    """Build a real TensorRT FP16/FP32 engine from ONNX using tensorrt API or trtexec.

    Raises TensorRTUnavailableError if TensorRT is not installed (never fakes engine creation).
    """
    src_onnx = Path(onnx_path)
    if not src_onnx.exists():
        raise InferenceError(f"Input ONNX model not found: '{src_onnx}'")
    dst_engine = Path(engine_path)
    dst_engine.parent.mkdir(parents=True, exist_ok=True)

    status = check_tensorrt_availability()
    if not status["available"]:
        raise TensorRTUnavailableError(
            "TensorRT (Python package 'tensorrt' or 'trtexec' binary) is NOT installed on this system. "
            "Install NVIDIA TensorRT for Windows CUDA 12.x (e.g., pip install tensorrt-cu12) or "
            "add trtexec.exe to PATH, or use '--backend onnx_cuda' for GPU acceleration."
        )

    if status["tensorrt_python_available"]:
        import tensorrt as trt  # type: ignore[import-not-found]

        trt_logger = trt.Logger(trt.Logger.WARNING)
        builder = trt.Builder(trt_logger)
        network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
        parser = trt.OnnxParser(network, trt_logger)

        with src_onnx.open("rb") as fh:
            if not parser.parse(fh.read()):
                errs = [str(parser.get_error(i)) for i in range(parser.num_errors)]
                raise InferenceError(f"TensorRT ONNX parsing failed: {errs}")

        config = builder.create_builder_config()
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_mb * 1024 * 1024)
        if fp16 and builder.platform_has_fast_fp16:
            config.set_flag(trt.BuilderFlag.FP16)

        profile = builder.create_optimization_profile()
        input_name = network.get_input(0).name
        profile.set_shape(
            input_name,
            (min_batch, 3, num_frames, image_size, image_size),
            (opt_batch, 3, num_frames, image_size, image_size),
            (max_batch, 3, num_frames, image_size, image_size),
        )
        config.add_optimization_profile(profile)

        serialized = builder.build_serialized_network(network, config)
        if serialized is None:
            raise InferenceError("TensorRT failed to build serialized engine.")
        dst_engine.write_bytes(bytes(serialized))
        return {
            "engine_path": str(dst_engine.resolve()),
            "builder": "tensorrt_python",
            "tensorrt_version": status["tensorrt_version"],
            "fp16": fp16,
        }

    # Fallback: trtexec CLI
    trtexec = str(status["trtexec_path"])
    cmd = [
        trtexec,
        f"--onnx={src_onnx}",
        f"--saveEngine={dst_engine}",
        f"--minShapes=input:{min_batch}x3x{num_frames}x{image_size}x{image_size}",
        f"--optShapes=input:{opt_batch}x3x{num_frames}x{image_size}x{image_size}",
        f"--maxShapes=input:{max_batch}x3x{num_frames}x{image_size}x{image_size}",
    ]
    if fp16:
        cmd.append("--fp16")
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise InferenceError(f"trtexec failed (exit {res.returncode}): {res.stderr[-800:]}")
    return {
        "engine_path": str(dst_engine.resolve()),
        "builder": "trtexec",
        "fp16": fp16,
    }


class BaseInferenceRunner(ABC):
    """Uniform local inference runner contract across PyTorch, ONNX Runtime, and TensorRT."""

    backend_name: str = "base"

    def __init__(
        self,
        class_mapping: ClassMapping,
        preprocessor: VideoPreprocessor,
        architecture_name: str,
        device_label: str,
        temperature: float = 1.0,
        recommended_threshold: float | None = None,
    ) -> None:
        self.class_mapping = class_mapping
        self.preprocessor = preprocessor
        self.architecture_name = architecture_name
        self.device_label = device_label
        self.temperature = float(temperature) if temperature > 0 else 1.0
        self.recommended_threshold = recommended_threshold

    @abstractmethod
    def predict_logits(self, batch_tensor: np.ndarray | torch.Tensor) -> np.ndarray:
        """Run batched inference on [B, C, T, H, W] float32 and return logits [B, num_classes]."""

    def predict_proba(self, batch_tensor: np.ndarray | torch.Tensor) -> np.ndarray:
        """Compute temperature-calibrated softmax probabilities [B, num_classes]."""
        logits = self.predict_logits(batch_tensor)
        return softmax_with_temperature(logits, temperature=self.temperature)

    def warmup(self, batch_size: int = 1) -> None:
        prep = self.preprocessor.preprocessing
        dummy = np.zeros(
            (batch_size, prep.channels, prep.num_frames, prep.image_size, prep.image_size),
            dtype=np.float32,
        )
        _ = self.predict_logits(dummy)

    def close(self) -> None:
        """Release accelerator resources."""


class PyTorchBehaviorRunner(BaseInferenceRunner):
    """Local PyTorch CUDA FP16 / CPU runner loading strictly offline from checkpoint."""

    backend_name: str = "pytorch"

    def __init__(
        self,
        checkpoint_path: str | Path,
        device: str = "cuda",
        amp_enabled: bool = True,
    ) -> None:
        self.device = resolve_device(device)
        self.amp_enabled = bool(amp_enabled)
        self.bundle = load_model_for_inference(checkpoint_path, device=self.device)
        for p in self.bundle.model.parameters():
            p.requires_grad_(False)
        super().__init__(
            class_mapping=self.bundle.class_mapping,
            preprocessor=self.bundle.preprocessor,
            architecture_name=self.bundle.model.architecture_name,
            device_label=str(self.device),
            temperature=self.bundle.temperature,
            recommended_threshold=self.bundle.recommended_confidence_threshold,
        )

    def predict_logits(self, batch_tensor: np.ndarray | torch.Tensor) -> np.ndarray:
        if isinstance(batch_tensor, np.ndarray):
            tensor = torch.from_numpy(batch_tensor)
        else:
            tensor = batch_tensor
        tensor = tensor.to(self.device, dtype=torch.float32, non_blocking=(self.device.type == "cuda"))
        with torch.inference_mode():
            with amp_autocast(device=self.device, enabled=self.amp_enabled, dtype_name="float16"):
                logits = self.bundle.model(tensor)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        return logits.float().cpu().numpy()

    def close(self) -> None:
        if self.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()


class ONNXRuntimeBehaviorRunner(BaseInferenceRunner):
    """ONNX Runtime accelerated runner supporting CUDAExecutionProvider (GPU) and CPU."""

    def __init__(
        self,
        onnx_path: str | Path,
        metadata_path: str | Path | None = None,
        use_cuda: bool = True,
        require_cuda: bool = True,
        cpu_threads: int | None = None,
    ) -> None:
        self.onnx_path = Path(onnx_path)
        if not self.onnx_path.exists():
            raise InferenceError(f"ONNX model not found: '{self.onnx_path}'")

        meta_file = (
            Path(metadata_path)
            if metadata_path is not None
            else self.onnx_path.with_suffix(".metadata.json")
        )
        if not meta_file.exists():
            raise InferenceError(
                f"Companion ONNX metadata JSON not found: '{meta_file}'. "
                "Export the ONNX model via scripts/export_onnx.py."
            )
        meta = load_json(meta_file)

        if use_cuda:
            configure_windows_cuda_dlls()

        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise InferenceError(f"onnxruntime is not installed: {exc}") from exc

        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if not use_cuda:
            # Tune thread count to physical cores (avoids hyper-threading thrash on 4-core Intel CPUs)
            resolved_threads = (
                max(1, int(cpu_threads))
                if cpu_threads is not None
                else max(1, min(4, (os.cpu_count() or 4) // 2 or 2))
            )
            sess_opts.intra_op_num_threads = resolved_threads
            sess_opts.inter_op_num_threads = 1
            sess_opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL

        if use_cuda:
            providers: list[Any] = [
                ("CUDAExecutionProvider", {"device_id": 0}),
                "CPUExecutionProvider",
            ]
        else:
            providers = ["CPUExecutionProvider"]

        self.session = ort.InferenceSession(
            str(self.onnx_path),
            sess_options=sess_opts,
            providers=providers,
        )
        active_providers = self.session.get_providers()
        if use_cuda and require_cuda and "CUDAExecutionProvider" not in active_providers:
            raise CUDAUnavailableError(
                f"ONNX Runtime CUDAExecutionProvider was requested but active providers are "
                f"{active_providers}. Ensure 'onnxruntime-gpu' is installed and CUDA/cuDNN DLLs are available."
            )

        self.active_providers = active_providers
        self.backend_name = (
            "onnx_cuda" if "CUDAExecutionProvider" in active_providers else "onnx_cpu"
        )
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

        cal = meta.get("calibration") or {}
        super().__init__(
            class_mapping=ClassMapping.from_dict(meta["class_mapping"]),
            preprocessor=VideoPreprocessor.from_metadata(meta["preprocessing"], is_train=False),
            architecture_name=str(meta.get("model_architecture", "unknown")),
            device_label="cuda:0 (ORT)" if self.backend_name == "onnx_cuda" else "cpu (ORT)",
            temperature=float(cal.get("temperature", 1.0)),
            recommended_threshold=(
                float(cal["recommended_confidence_threshold"])
                if cal.get("recommended_confidence_threshold") is not None
                else None
            ),
        )
        logger.info(
            "Initialized ONNXRuntimeBehaviorRunner('%s') | active_providers=%s | T=%.4f",
            self.onnx_path.name,
            self.active_providers,
            self.temperature,
        )

    def predict_logits(self, batch_tensor: np.ndarray | torch.Tensor) -> np.ndarray:
        arr = (
            batch_tensor.detach().cpu().numpy().astype(np.float32, copy=False)
            if isinstance(batch_tensor, torch.Tensor)
            else np.asarray(batch_tensor, dtype=np.float32)
        )
        outputs = self.session.run([self.output_name], {self.input_name: arr})
        return np.asarray(outputs[0], dtype=np.float32)


class TensorRTBehaviorRunner(BaseInferenceRunner):
    """TensorRT FP16/FP32 runtime using PyTorch CUDA memory buffers (no pycuda needed)."""

    backend_name: str = "tensorrt"

    def __init__(
        self,
        engine_path: str | Path,
        metadata_path: str | Path,
    ) -> None:
        status = check_tensorrt_availability()
        if not status["tensorrt_python_available"]:
            raise TensorRTUnavailableError(
                "TensorRT Python package is not installed on this host. "
                "Install 'tensorrt-cu12' or use backend='onnx_cuda' / 'pytorch'."
            )

        eng = Path(engine_path)
        meta_file = Path(metadata_path)
        if not eng.exists():
            raise InferenceError(f"TensorRT engine file not found: '{eng}'")
        if not meta_file.exists():
            raise InferenceError(f"Metadata file for TensorRT engine not found: '{meta_file}'")

        self.device = resolve_device("cuda")
        meta = load_json(meta_file)

        import tensorrt as trt  # type: ignore[import-not-found]

        trt_logger = trt.Logger(trt.Logger.WARNING)
        runtime = trt.Runtime(trt_logger)
        self.engine = runtime.deserialize_cuda_engine(eng.read_bytes())
        if self.engine is None:
            raise InferenceError(f"Failed deserializing TensorRT engine '{eng}'.")
        self.context = self.engine.create_execution_context()
        self.input_name = self.engine.get_tensor_name(0)
        self.output_name = self.engine.get_tensor_name(1)

        cal = meta.get("calibration") or {}
        super().__init__(
            class_mapping=ClassMapping.from_dict(meta["class_mapping"]),
            preprocessor=VideoPreprocessor.from_metadata(meta["preprocessing"], is_train=False),
            architecture_name=str(meta.get("model_architecture", "unknown")),
            device_label="cuda:0 (TensorRT)",
            temperature=float(cal.get("temperature", 1.0)),
            recommended_threshold=(
                float(cal["recommended_confidence_threshold"])
                if cal.get("recommended_confidence_threshold") is not None
                else None
            ),
        )

    def predict_logits(self, batch_tensor: np.ndarray | torch.Tensor) -> np.ndarray:
        x = (
            torch.from_numpy(np.ascontiguousarray(batch_tensor, dtype=np.float32))
            if isinstance(batch_tensor, np.ndarray)
            else batch_tensor.contiguous().float()
        ).to(self.device)
        self.context.set_input_shape(self.input_name, tuple(x.shape))
        out_shape = tuple(self.context.get_tensor_shape(self.output_name))
        out = torch.empty(out_shape, dtype=torch.float32, device=self.device)
        self.context.set_tensor_address(self.input_name, int(x.data_ptr()))
        self.context.set_tensor_address(self.output_name, int(out.data_ptr()))
        stream = torch.cuda.current_stream(self.device)
        self.context.execute_async_v3(stream_handle=stream.cuda_stream)
        stream.synchronize()
        return out.cpu().numpy()


def create_inference_runner(
    backend: str = "pytorch",
    checkpoint_path: str | Path | None = None,
    onnx_path: str | Path | None = None,
    tensorrt_engine_path: str | Path | None = None,
    metadata_path: str | Path | None = None,
    device: str = "cuda",
    amp_enabled: bool = True,
    cpu_threads: int | None = None,
) -> BaseInferenceRunner:
    """Factory creating PyTorch, ONNX Runtime CUDA/CPU, or TensorRT FP16 inference runners."""
    key = backend.strip().lower()
    if key == "pytorch":
        if checkpoint_path is None:
            raise InferenceError("checkpoint_path is required when backend='pytorch'.")
        if device.strip().lower() == "cpu" and cpu_threads is not None:
            torch.set_num_threads(max(1, int(cpu_threads)))
        return PyTorchBehaviorRunner(
            checkpoint_path=checkpoint_path,
            device=device,
            amp_enabled=amp_enabled,
        )
    if key == "onnx_cuda":
        if onnx_path is None:
            raise InferenceError("onnx_path is required when backend='onnx_cuda'.")
        return ONNXRuntimeBehaviorRunner(
            onnx_path=onnx_path,
            metadata_path=metadata_path,
            use_cuda=True,
            require_cuda=True,
        )
    if key == "onnx_cpu":
        if onnx_path is None:
            raise InferenceError("onnx_path is required when backend='onnx_cpu'.")
        return ONNXRuntimeBehaviorRunner(
            onnx_path=onnx_path,
            metadata_path=metadata_path,
            use_cuda=False,
            require_cuda=False,
            cpu_threads=cpu_threads,
        )
    if key == "tensorrt":
        if tensorrt_engine_path is None or metadata_path is None:
            raise InferenceError("tensorrt_engine_path and metadata_path are required when backend='tensorrt'.")
        return TensorRTBehaviorRunner(
            engine_path=tensorrt_engine_path,
            metadata_path=metadata_path,
        )
    raise InferenceError(
        f"Unsupported inference backend '{backend}'. Choose 'pytorch', 'onnx_cuda', 'onnx_cpu', or 'tensorrt'."
    )
