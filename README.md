# AI Behavior Detection

A local video analytics toolkit for training and running human behavior classifiers with PyTorch, CUDA, OpenCV, and ONNX Runtime. The default Phase 1 model is R3D-18, configured for `normal` and `fighting` classes and designed to run on Windows with an NVIDIA GPU.

The system keeps video processing and model inference on the local machine. Predictions are advisory signals for operator review; confidence scores do not establish real-world accuracy. No face recognition or personal identity classification is included.

## Capabilities

- Configuration-driven datasets, class mappings, preprocessing, and training.
- Video validation, SHA-256 duplicate detection, source-group splitting, and leakage audits.
- R3D-18 transfer learning, mixed-precision training, checkpoint resume, and independent evaluation.
- Sliding-window video prediction and realtime webcam, file, or RTSP inference.
- ONNX export with ONNX Runtime numerical parity checks (CPU & CUDA GPU).
- Extensible model registry supporting `r3d_18`, `r2plus1d_18`, `swin3d_t`, `x3d_m`, `slowfast_r50`, and `videomae`.
- Phase 2 probability calibration (Temperature Scaling) and validation-only false-alarm threshold optimization.
- Optional YOLO + ByteTrack person tracking and interaction cluster ROI cropping (no face/identity recognition).
- GPU acceleration via ONNX Runtime CUDA, optional TensorRT FP16 engine export, and FFmpeg NVDEC hardware decoding.
- FastAPI REST/WebSocket, gRPC, EventBus/Message Queue, and Multi-Camera Orchestrator for ASP.NET Core / Angular integration.

## Requirements

- Windows 10/11, 64-bit
- Python 3.11
- NVIDIA GPU and a compatible driver for CUDA workloads; `rtx3070.yaml` targets an RTX 3070 with 8 GB VRAM
- CPU-only inference is supported with `configs/cpu.yaml` or `configs/phase2_cpu.yaml`
- FFmpeg on `PATH` for broader video and stream compatibility

CPU execution is available for supported workflows. A CUDA request fails explicitly if CUDA is unavailable.

## Quick start

Run these commands from the repository root in PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements-pytorch-cu126.txt
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts/check_gpu.py --require-cuda
```

The CUDA PyTorch requirements must be installed before the remaining packages. To use a different supported CUDA build, choose the matching PyTorch installation instructions and avoid replacing it with a CPU-only build.

### CPU-only setup and Phase 2 service

On a machine without an NVIDIA GPU, install the CPU wheels and use the CPU profile. Do not run `scripts/check_gpu.py --require-cuda` for this setup.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements-pytorch-cpu.txt
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install -r requirements-phase2-cpu.txt

# Run the local Phase 2 service on CPU with the existing checkpoint
.\.venv\Scripts\python.exe scripts/serve_api.py `
  --config configs/phase2_cpu.yaml `
  --weights checkpoints/best_model.pth `
  --backend pytorch `
  --device cpu `
  --host 127.0.0.1
```

The CPU service profile starts with one camera, uses all logical processors for PyTorch inference, disables FP16 and NVDEC, and leaves ROI tracking off by default. CPU use may stay near 100% and other applications may feel slower. Enable ROI tracking only after its CPU performance and detection quality have been checked on representative footage.

## Dataset

Place labeled videos under `datasets/raw/<class>/`. The default classes are `normal` and `fighting`; configure additional classes in YAML or enable class discovery.

```text
datasets/raw/
├── normal/
├── fighting/
└── metadata.csv  # optional source_group_id mappings
```

Prepare and audit the dataset before training:

```powershell
.\.venv\Scripts\python.exe scripts/prepare_dataset.py --config configs/rtx3070.yaml
```

The preparation pipeline leaves source videos untouched, detects corrupt and duplicate files, and checks that related source groups do not cross dataset splits. Review the metadata and audit output before training.

## Train and run

```powershell
# Technical pipeline check using temporary synthetic videos
.\.venv\Scripts\python.exe scripts/smoke_test.py --device cuda

# Train or resume from a local checkpoint
.\.venv\Scripts\python.exe scripts/train.py --config configs/rtx3070.yaml
.\.venv\Scripts\python.exe scripts/train.py --config configs/rtx3070.yaml --resume checkpoints/latest/latest_model.pth

# Simple local web UI to monitor training progress (http://127.0.0.1:8080)
.\.venv\Scripts\python.exe scripts/training_ui.py --open-browser

# Evaluate, predict, run realtime inference, or export ONNX
.\.venv\Scripts\python.exe scripts/evaluate.py --weights checkpoints/best/best_model.pth
.\.venv\Scripts\python.exe scripts/predict.py --weights checkpoints/best/best_model.pth --source sample.mp4
.\.venv\Scripts\python.exe scripts/realtime.py --weights checkpoints/best/best_model.pth --source 0
.\.venv\Scripts\python.exe scripts/export_onnx.py --weights checkpoints/best/best_model.pth

# Run the test suite
.\.venv\Scripts\python.exe -m pytest -v

# Phase 2: calibration, model comparison, accelerated ROI prediction, and REST/WS/gRPC service
.\.venv\Scripts\python.exe scripts/calibrate.py --weights checkpoints/best/best_model.pth --output-weights checkpoints/best/best_model_calibrated.pth
.\.venv\Scripts\python.exe scripts/compare_models.py --device cuda
.\.venv\Scripts\python.exe scripts/predict.py --onnx checkpoints/exported/r3d18_behavior.onnx --backend onnx_cuda --roi-tracking --source sample.mp4
.\.venv\Scripts\python.exe scripts/serve_api.py --config configs/phase2_rtx3070.yaml --weights checkpoints/best/best_model_calibrated.pth --enable-grpc
```

Inference and resume load model weights from local checkpoints. A first training run with pretrained weights may need network access to download the Kinetics-400 weights if they are not already cached.

## Configuration and documentation

- `configs/base.yaml` — shared defaults
- `configs/cpu.yaml` — CPU-only Phase 1 profile
- `configs/phase2_cpu.yaml` — CPU-only Phase 2 service profile
- `configs/rtx3070.yaml` — Windows and RTX 3070 training profile
- `configs/phase2_rtx3070.yaml` — Phase 2 calibration, tracking ROI, NVDEC, acceleration, and service profile
- `configs/smoke_test.yaml` — temporary synthetic-data checks
- `docs/ARCHITECTURE.md` — system design and extension points
- `docs/DATASET_GUIDE.md` — dataset structure, metadata, and leakage prevention
- `docs/TRAINING_GUIDE.md` — training and checkpoint workflows
- `docs/INFERENCE_GUIDE.md` — video, realtime, and ONNX usage
- `docs/PHASE2_GUIDE.md` — Phase 2 calibration, multi-architecture, YOLO+ByteTrack ROI, ORT-CUDA/TensorRT/NVDEC, and REST/WS/gRPC guide
- `docs/TROUBLESHOOTING.md` — environment and runtime troubleshooting
- `docs/IMPLEMENTATION_STATUS.md` — Phase 1 & Phase 2 verification status
- `AGENTS.md` — repository engineering and safety requirements

Synthetic smoke tests validate software behavior only. They do not measure real-world detection accuracy. Evaluate any trained model on representative, independently held-out video before operational use. Keep RTSP credentials out of source control and logs.
