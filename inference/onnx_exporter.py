"""ONNX model export, graph validation, and PyTorch vs ONNX Runtime numerical parity verifier."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from core.config import ONNXConfig
from core.exceptions import ONNXExportError
from core.logging import get_logger
from inference.accelerators import configure_windows_cuda_dlls
from models.checkpoint import load_model_for_inference
from utils.io import save_json_atomic

logger = get_logger(__name__)


@dataclass
class ONNXExportResult:
    """Exported ONNX artifact paths and numerical parity verification report."""

    onnx_path: Path
    metadata_path: Path
    opset_version: int
    dynamic_batch: bool
    exporter_backend: str
    parity_passed: bool
    parity_results: dict[str, dict[str, Any]]


class ONNXExporter:
    """Export a locally trained checkpoint to ONNX and verify parity against ONNX Runtime."""

    def __init__(self, checkpoint_path: str | Path) -> None:
        self.checkpoint_path = Path(checkpoint_path)

    def export(
        self,
        output_path: str | Path | None = None,
        onnx_config: ONNXConfig | None = None,
    ) -> ONNXExportResult:
        cfg = onnx_config or ONNXConfig()
        target_onnx = Path(output_path) if output_path is not None else Path(cfg.output_path)
        target_onnx.parent.mkdir(parents=True, exist_ok=True)

        try:
            import onnx
            import onnxruntime as ort
        except ImportError as exc:
            raise ONNXExportError(
                f"Missing ONNX dependency ({exc}). Install with: pip install onnx onnxscript onnxruntime"
            ) from exc

        # Load model strictly offline on CPU for deterministic clean graph tracing
        bundle = load_model_for_inference(self.checkpoint_path, device=torch.device("cpu"))
        model = bundle.model
        model.eval()

        prep = bundle.preprocessor.preprocessing
        # Use batch_size=2 for tracing dynamic batch to avoid torch.export 0/1 specialization
        trace_batch = 2 if cfg.dynamic_batch else 1
        dummy_input = torch.randn(
            trace_batch,
            prep.channels,
            prep.num_frames,
            prep.image_size,
            prep.image_size,
            dtype=torch.float32,
        )

        exporter_backend = self._export_with_compatible_backend(
            model=model,
            dummy_input=dummy_input,
            target_onnx=target_onnx,
            opset_version=int(cfg.opset_version),
            dynamic_batch=bool(cfg.dynamic_batch),
        )

        # Validate ONNX graph integrity via file path (supports single-file or external data)
        try:
            onnx.checker.check_model(str(target_onnx))
        except Exception as exc:
            raise ONNXExportError(
                f"Exported ONNX model failed onnx.checker.check_model: {exc}"
            ) from exc

        # Run numerical parity verification in ONNX Runtime across configured batch sizes
        verify_batches: Sequence[int] = cfg.verify_batch_sizes if cfg.dynamic_batch else [1]
        if not verify_batches:
            verify_batches = [1]

        try:
            session = ort.InferenceSession(
                str(target_onnx),
                providers=["CPUExecutionProvider"],
            )
        except Exception as exc:
            raise ONNXExportError(
                f"ONNX Runtime failed to initialize InferenceSession for '{target_onnx}': {exc}"
            ) from exc

        input_name = session.get_inputs()[0].name
        output_name = session.get_outputs()[0].name

        rng = np.random.default_rng(12345)
        parity_results: dict[str, dict[str, Any]] = {}
        all_passed = True

        with torch.inference_mode():
            for batch_size in verify_batches:
                sample_np = rng.standard_normal(
                    size=(batch_size, prep.channels, prep.num_frames, prep.image_size, prep.image_size)
                ).astype(np.float32)
                sample_torch = torch.from_numpy(sample_np)

                pt_logits = model(sample_torch).cpu().numpy()
                ort_logits = session.run([output_name], {input_name: sample_np})[0]

                if pt_logits.shape != ort_logits.shape:
                    raise ONNXExportError(
                        f"Output shape mismatch for batch_size={batch_size}: "
                        f"PyTorch={pt_logits.shape} vs ONNXRuntime={ort_logits.shape}"
                    )

                abs_diff = np.abs(pt_logits - ort_logits)
                max_abs = float(np.max(abs_diff))
                mean_abs = float(np.mean(abs_diff))
                passed = bool(np.allclose(pt_logits, ort_logits, atol=cfg.atol, rtol=cfg.rtol))
                if not passed:
                    all_passed = False

                parity_results[f"batch_{batch_size}"] = {
                    "batch_size": int(batch_size),
                    "output_shape": list(ort_logits.shape),
                    "max_abs_diff": max_abs,
                    "mean_abs_diff": mean_abs,
                    "atol": float(cfg.atol),
                    "rtol": float(cfg.rtol),
                    "passed": passed,
                }

        metadata_path = target_onnx.with_suffix(".metadata.json")
        metadata_payload = {
            "exported_at": datetime.now(timezone.utc).isoformat(),
            "source_checkpoint": str(self.checkpoint_path.resolve()),
            "onnx_path": str(target_onnx.resolve()),
            "model_architecture": model.architecture_name,
            "model_version": model.model_version,
            "exporter_backend": exporter_backend,
            "opset_version": int(cfg.opset_version),
            "dynamic_batch": bool(cfg.dynamic_batch),
            "input_name": input_name,
            "output_name": output_name,
            "input_shape_example": [1, prep.channels, prep.num_frames, prep.image_size, prep.image_size],
            "class_mapping": bundle.class_mapping.to_dict(),
            "preprocessing": bundle.preprocessor.to_metadata(),
            "calibration": bundle.calibration,
            "parity_passed": all_passed,
            "parity_results": parity_results,
            "torch_version": torch.__version__,
            "onnx_version": getattr(onnx, "__version__", "unknown"),
            "onnxruntime_version": getattr(ort, "__version__", "unknown"),
        }
        save_json_atomic(metadata_payload, metadata_path)

        if not all_passed:
            raise ONNXExportError(
                f"ONNX Runtime numerical parity check FAILED (atol={cfg.atol}, rtol={cfg.rtol}). "
                f"Details: {parity_results}"
            )

        logger.info(
            "ONNX export succeeded (%s) -> '%s' | parity=%s",
            exporter_backend,
            target_onnx,
            {k: f"max_diff={v['max_abs_diff']:.2e}" for k, v in parity_results.items()},
        )
        return ONNXExportResult(
            onnx_path=target_onnx,
            metadata_path=metadata_path,
            opset_version=int(cfg.opset_version),
            dynamic_batch=bool(cfg.dynamic_batch),
            exporter_backend=exporter_backend,
            parity_passed=all_passed,
            parity_results=parity_results,
        )

    def _export_with_compatible_backend(
        self,
        model: torch.nn.Module,
        dummy_input: torch.Tensor,
        target_onnx: Path,
        opset_version: int,
        dynamic_batch: bool,
    ) -> str:
        """Export using modern PyTorch 2.x dynamo ONNX exporter with legacy fallback."""
        errors: list[str] = []

        # Attempt 1: Modern PyTorch 2.x torch.export / dynamo ONNX exporter (zero deprecation warnings)
        try:
            dynamo_kwargs: dict[str, Any] = {
                "f": str(target_onnx),
                "input_names": ["input"],
                "output_names": ["logits"],
                "opset_version": opset_version,
                "dynamo": True,
                "external_data": False,
            }
            if dynamic_batch:
                batch_dim = torch.export.Dim("batch_size", min=1, max=64)
                dynamo_kwargs["dynamic_shapes"] = {"x": {0: batch_dim}}
            with torch.inference_mode():
                torch.onnx.export(model, (dummy_input,), **dynamo_kwargs)
            return f"dynamo_opset_{opset_version}"
        except Exception as exc:
            errors.append(f"Dynamo (dynamo=True) export failed: {exc}")

        # Attempt 2: Legacy TorchScript ONNX exporter fallback for older PyTorch versions
        try:
            export_kwargs: dict[str, Any] = {
                "f": str(target_onnx),
                "input_names": ["input"],
                "output_names": ["logits"],
                "opset_version": min(opset_version, 17),
                "do_constant_folding": True,
                "dynamo": False,
            }
            if dynamic_batch:
                export_kwargs["dynamic_axes"] = {
                    "input": {0: "batch_size"},
                    "logits": {0: "batch_size"},
                }
            with torch.inference_mode():
                torch.onnx.export(model, (dummy_input[:1],), **export_kwargs)
            return f"torchscript_opset_{export_kwargs['opset_version']}"
        except Exception as exc:
            errors.append(f"TorchScript fallback export failed: {exc}")

        raise ONNXExportError(
            "All ONNX export backends failed. Details:\n- " + "\n- ".join(errors)
        )
