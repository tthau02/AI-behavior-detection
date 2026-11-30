# Trạng thái Triển khai — Phase 1 (`IMPLEMENTATION_STATUS.md`)

Cập nhật lần cuối: **2026-11-30**

## 1. Môi trường Đã Kiểm chứng Thực tế

- **Hệ điều hành**: Windows 10/11 (AMD64)
- **GPU**: NVIDIA GeForce RTX 3070 (Compute Capability 8.6, 8191.5 MB VRAM), Driver 610.88
- **Python**: `3.11.9` (trong `.venv` cục bộ)
- **PyTorch / Torchvision**: `2.14.1+cu126` / `0.29.1+cu126` (CUDA `12.6`, cuDNN `91002`, **không phải bản CPU-only**)
- **FFmpeg**: `9.0.2-full_build` (sẵn có trên `PATH`)
- **Các thư viện chính đã cài & kiểm chứng**: `opencv-python 5.1.0.95`, `numpy 2.4.6`, `scikit-learn 1.9.1`, `matplotlib 3.11.2`, `tensorboard 2.21.0`, `PyYAML 6.0.4`, `tqdm 4.70.1`, `onnx 1.23.2`, `onnxscript 0.7.2`, `onnxruntime 1.32.0`, `pytest 9.2.0`

## 2. Trạng thái Các Thành phần Phase 1

| Hạng mục | Trạng thái | Ghi chú kiểm chứng |
|---|---|---|
| Kiến trúc module (`core`, `data`, `models`, `training`, `inference`, `utils`, `scripts`, `configs`, `tests`, `docs`) | Hoàn thành | Đầy đủ type hints, logging, error handling, không hardcode |
| Cấu hình YAML cho RTX 3070 (`configs/base.yaml`, `configs/rtx3070.yaml`, `configs/smoke_test.yaml`) | Hoàn thành | Kiểm thử kế thừa `_base_` và validation |
| Kiểm tra GPU & CUDA nghiêm ngặt (`scripts/check_gpu.py`, `core/device.py`) | Hoàn thành | Đã chạy thực tế trên RTX 3070, xác nhận không fallback ngầm sang CPU |
| Dataset Manager chống Data Leakage (`data/manager.py`, `scripts/prepare_dataset.py`) | Hoàn thành | Đã test phát hiện video hỏng, trùng lặp SHA-256, chia nhóm `source_group_id`, cảnh báo thiếu metadata và mất cân bằng lớp |
| Video Preprocessing dùng chung (`data/video_io.py`, `data/transforms.py`) | Hoàn thành | Đã test BGR->RGB, shape `[3, 16, 112, 112]`, padding video 1–5 frame, augmentation đồng nhất theo clip, chuẩn hóa Kinetics-400 |
| ModelFactory & R3D-18 (`models/base.py`, `factory.py`, `r3d18.py`, `checkpoint.py`) | Hoàn thành | Đã test forward pass 2 class & 7 class, freeze/unfreeze từng tầng, load checkpoint offline không tải mạng |
| Training Engine + AMP FP16 + Gradient Accumulation + Resume (`training/engine.py`, `scripts/train.py`) | Hoàn thành | Đã chạy smoke test trên cả CPU và RTX 3070 (`batch_size=4`, `grad_accum=4`, `num_workers=2`, TensorBoard, peak VRAM ~1.0–1.3 GB) |
| Model Evaluation + Báo cáo & Biểu đồ (`training/evaluator.py`, `scripts/evaluate.py`) | Hoàn thành | Đã xuất đủ JSON, CSV, classification report, confusion matrix PNG và 3 biểu đồ training |
| Video Prediction bằng Sliding Window (`inference/predictor.py`, `scripts/predict.py`) | Hoàn thành | Đã test trên video tổng hợp, xuất được video overlay MP4 và JSON |
| Realtime Inference (`inference/stream_reader.py`, `inference/realtime.py`, `scripts/realtime.py`) | Hoàn thành kỹ thuật | Đã test chế độ headless với stream video cục bộ, smoothing, consecutive detections, cooldown và ẩn mật khẩu RTSP |
| ONNX Export & Numerical Parity (`inference/onnx_exporter.py`, `scripts/export_onnx.py`) | Hoàn thành | Đã xuất thành công bằng `dynamo_opset_18` (dynamic batch B=1, B=2), sai số tuyệt đối tối đa `~1.4e-7 – 3.3e-7` (< `1e-3`) |
| Benchmark phần cứng (`scripts/benchmark.py`) | Hoàn thành | Đã đo thực tế trên RTX 3070 (FP16) và ONNX Runtime CPU |
| Bộ Unit Test & Integration Test (`tests/`) | Hoàn thành | 46/46 test case Phase 1 + Phase 2 PASS (0 lỗi, 0 cảnh báo) |
| Tài liệu tiếng Việt (`README.md`, `AGENTS.md`, `docs/*.md`) | Hoàn thành | Đầy đủ hướng dẫn cài đặt, vận hành Phase 1 & Phase 2 và xử lý sự cố Windows |

## 2.1. Trạng thái Các Thành phần Phase 2

| Hạng mục Phase 2 | Trạng thái | Ghi chú kiểm chứng |
|---|---|---|
| Temperature Scaling & tối ưu `confidence_threshold` (`training/calibration.py`, `scripts/calibrate.py`) | Hoàn thành | Kiểm chứng trên tập `val`, cấm `split="test"`, giảm NLL/ECE/Brier, xuất biểu đồ và nhúng tự động vào checkpoint + ONNX metadata |
| 6 kiến trúc trong `ModelFactory` (`r3d_18`, `r2plus1d_18`, `swin3d_t`, `x3d_m`, `slowfast_r50`, `videomae`, `scripts/compare_models.py`) | Hoàn thành | Đã test forward/freeze/unfreeze/offline checkpoint cho cả 6 kiến trúc và benchmark thực tế trên RTX 3070 8GB |
| Person Detection (YOLO + Motion fallback) + ByteTrack 2 giai đoạn + Interaction ROI Cropping (`tracking/`) | Hoàn thành | Đã test phục hồi track bị che khuất (Stage 2 ByteTrack), gom cụm tương tác nhiều người và suy luận video có ROI overlay |
| ONNX Runtime CUDA (`onnxruntime-gpu 1.24.4`, CUDA 12 + cuDNN 9) | Hoàn thành | Đã chạy `CUDAExecutionProvider` thực tế trên RTX 3070 và đối chiếu sai số với PyTorch (`< 1e-3`) |
| TensorRT FP16 (`inference/accelerators.py`, `scripts/export_tensorrt.py`) | Sẵn sàng tích hợp | Đã triển khai builder/runner thật; máy hiện tại chưa cài `tensorrt`/`trtexec` nên báo `TensorRTUnavailableError` trung thực |
| Giải mã phần cứng FFmpeg NVDEC (`-hwaccel cuda` trong `stream_reader.py`) | Hoàn thành | Đã xác nhận `ffmpeg -hwaccels` hỗ trợ `cuda` và kiểm thử mở/đọc/dọn tiến trình con sạch |
| FastAPI REST + WebSocket + gRPC + EventBus + Multi-Camera Orchestrator (`services/`, `scripts/serve_api.py`) | Hoàn thành | Đã kiểm thử thực tế REST, WebSocket push, FileJSONL queue, ẩn credential RTSP, 2 camera song song và gRPC client/server round-trip |

## 3. Hạng mục Chưa Thể Kiểm chứng (Cần Môi trường / Dữ liệu Thực tế từ Người dùng)

1. **Độ chính xác nhận diện hành vi thực tế (`normal` vs `fighting`) và hiệu quả giảm false alarm ngoài thực địa**:
   - Chưa có bộ dataset video đánh nhau thật trong `datasets/raw/`.
2. **Trọng số Pretrained YOLO (`yolo11n.pt`) và Kinetics-400 / VideoMAE (`pretrained=True`)**:
   - Kiểm thử tự động dùng `pretrained=False` và `MotionPersonDetector` để tránh tải tệp trọng số lớn không được yêu cầu; lần chạy chính thức đầu tiên sẽ tự tải cache từ nguồn chính thức rồi chạy offline.
3. **Biên dịch & chạy thực tế TensorRT `.engine`**:
   - Máy hiện tại chưa cài gói `tensorrt-cu12` hay `trtexec.exe` (đã xác nhận qua `scripts/export_tensorrt.py --check-only`).
4. **Webcam vật lý, nhiều Camera IP RTSP thật với NVDEC H.264/H.265 và kết nối ASP.NET Core / Angular thật**:
   - Đã kiểm chứng kỹ thuật bằng video cục bộ, FastAPI `TestClient` (REST + WebSocket) và gRPC loopback cục bộ; cần kiểm thử thực tế với hạ tầng camera RTSP và ứng dụng Frontend/Backend của bạn.
