# Hướng dẫn Phase 2 — Calibration, Đa kiến trúc, YOLO+ByteTrack ROI, Tăng tốc GPU & Tích hợp Hệ thống

Phase 2 mở rộng trực tiếp trên nền tảng AI Core của Phase 1 mà **giữ nguyên tương thích ngược 100%** với mọi lệnh và checkpoint Phase 1.

---

## 1. Cài đặt Dependency Phase 2 (Windows PowerShell)

Sau khi đã cài `requirements-pytorch-cu126.txt` và `requirements.txt` trong `.venv`:

```powershell
# BẮT BUỘC gỡ onnxruntime CPU trước khi cài onnxruntime-gpu để tránh xung đột thư mục gói
pip uninstall -y onnxruntime
pip install -r requirements-phase2.txt
```

> **Lưu ý quan trọng về tương thích CUDA**: `requirements-phase2.txt` cố định `onnxruntime-gpu>=1.18.0,<1.25.0` để tương thích trực tiếp với bộ DLL CUDA 12.6 + cuDNN 9 đi kèm `torch 2.14.1+cu126` (bản `onnxruntime-gpu>=1.25` chuyển sang CUDA 13). Hệ thống tự động nạp thư mục `torch/lib` qua `configure_windows_cuda_dlls()`.

---

## 2. Trụ cột 1 — Hiệu chỉnh Xác suất & Tối ưu Ngưỡng (`Calibration`)

Giúp giảm tỷ lệ cảnh báo đánh nhau giả (`fighting` false positives) trên camera thực tế mà **tuyệt đối không dùng tập `test`** (chỉ chạy trên tập `val` để chống rò rỉ dữ liệu):

```powershell
python scripts/calibrate.py `
  --weights checkpoints/best/best_model.pth `
  --config configs/phase2_rtx3070.yaml `
  --alert-class fighting `
  --max-fpr 0.05 `
  --output-dir outputs/calibration `
  --output-weights checkpoints/best/best_model_calibrated.pth
```

**Đầu ra tại `outputs/calibration/`**:
- `calibration_report.json`: NLL, Brier Score, ECE, MCE trước và sau Temperature Scaling, nhiệt độ `T`, ngưỡng `recommended_confidence_threshold`.
- `threshold_sweep.csv`: Bảng quét Precision / Recall / F1 / FPR / FNR / Youden's J theo từng mức ngưỡng.
- `reliability_diagram.png`: Biểu đồ độ tin cậy trước vs sau Temperature Scaling.
- `threshold_curve.png`: Đường cong Precision / Recall / F1 / Fighting FPR theo ngưỡng.
- `checkpoints/best/best_model_calibrated.pth`: Checkpoint đã nhúng `temperature` và `recommended_confidence_threshold` — tự động được áp dụng bởi `predict.py`, `realtime.py`, `export_onnx.py` và `serve_api.py`.

---

## 3. Trụ cột 2 — Đa kiến trúc AI qua `ModelFactory`

Hệ thống hiện đăng ký **6 kiến trúc video** kế thừa `BaseVideoModel`:

| Tên kiến trúc (`model.architecture`) | Đặc điểm chính | Pretrained Weights |
|---|---|---|
| `r3d_18` | 3D ResNet-18 (mặc định Phase 1), nhanh & ổn định | Torchvision Kinetics-400 |
| `r2plus1d_18` | Tích chập phân tách không gian 2D + thời gian 1D | Torchvision Kinetics-400 |
| `swin3d_t` | Video Swin Transformer Tiny (hierarchical 3D attention) | Torchvision Kinetics-400 |
| `x3d_m` | 3D Depthwise Separable + SE cực nhẹ (~2.95M params, VRAM rất thấp) | Native offline / `pytorchvideo` hub |
| `slowfast_r50` | Nhánh Slow (ngữ nghĩa không gian) + nhánh Fast (chuyển động mịn) + lateral fusion | Native offline / `pytorchvideo` hub |
| `videomae` | VideoMAE Vision Transformer (HuggingFace `transformers`) | `MCG-NJU/videomae-base-finetuned-kinetics` / offline config |

### So sánh hiệu năng thực tế trên NVIDIA RTX 3070 8GB (`scripts/compare_models.py`)

Chạy lệnh đo trade-off tốc độ & VRAM trên chính GPU của bạn:

```powershell
python scripts/compare_models.py --device cuda --batch-size 1 --warmup 5 --runs 20
```

Kết quả đo thực tế trên RTX 3070 8GB (FP16, tensor `[1, 3, 16, 112, 112]`, chưa tính độ chính xác trên dataset thật):

| Kiến trúc | Tham số (M) | Mean Latency (ms) | P95 (ms) | Clips/s | Peak VRAM (MB) |
|---|---:|---:|---:|---:|---:|
| `r3d_18` | 33.17 | 5.36 | 6.38 | 186.5 | 178.2 |
| `swin3d_t` | 27.85 | 9.19 | 9.61 | 108.8 | 215.2 |
| `r2plus1d_18` | 31.30 | 10.00 | 10.90 | 100.0 | 190.4 |
| `x3d_m` | 2.95 | 12.86 | 16.41 | 77.8 | 36.0 |
| `slowfast_r50` | 33.56 | 16.11 | 29.68 | 62.1 | 152.8 |
| `videomae` (compact offline 6L/384d) | 11.24 | 4.79 | 5.00 | 208.8 | 67.0 |

Để huấn luyện một kiến trúc khác, chỉ cần đổi `model.architecture` trong YAML (ví dụ `swin3d_t` hoặc `r2plus1d_18`) và chạy lại `scripts/train.py`.

---

## 4. Trụ cột 3 — Person Detection + ByteTrack + Khoanh vùng Tương tác (ROI Cropping)

Trong camera giám sát góc rộng, người đánh nhau thường chỉ chiếm một góc nhỏ của khung hình 1080p. Module `tracking/` giải quyết vấn đề này mà **không nhận diện khuôn mặt hay danh tính**:

1. **Person Detector (`tracking/detector.py`)**:
   - `yolo`: Ultralytics YOLO lọc nghiêm ngặt COCO class `0` (`person`).
   - `motion_fallback`: Bộ tách vùng chuyển động OpenCV chạy hoàn toàn offline không cần tải trọng số YOLO.
2. **ByteTrack (`tracking/bytetrack.py`)**:
   - Bộ lọc Kalman 8 chiều + thuật toán Hungarian **2 giai đoạn** (giai đoạn 2 phục hồi đối tượng bị che khuất bằng detection độ tin cậy thấp).
3. **Interaction ROI Cropper (`tracking/roi.py`)**:
   - Gom cụm các người đang đứng gần / chồng lấn bounding box thành các **cụm tương tác**, mở rộng ngữ cảnh +25% và cắt clip ổn định qua cả `T` frame trước khi đưa vào bộ phân loại hành vi.

Sử dụng với video hoặc realtime:

```powershell
python scripts/predict.py `
  --weights checkpoints/best/best_model_calibrated.pth `
  --source wide_camera.mp4 `
  --roi-tracking `
  --output-video outputs/wide_roi_overlay.mp4 `
  --output-json outputs/wide_roi_result.json
```

---

## 5. Trụ cột 4 — Tăng tốc Suy luận (ONNX CUDA / TensorRT / NVDEC) & Dịch vụ Tích hợp

### 5.1. ONNX Runtime CUDA (`CUDAExecutionProvider`)

Xuất ONNX từ checkpoint đã hiệu chỉnh (kèm `calibration` trong `.metadata.json`) và chạy suy luận trên GPU bằng ONNX Runtime:

```powershell
python scripts/export_onnx.py --weights checkpoints/best/best_model_calibrated.pth
python scripts/predict.py --onnx checkpoints/exported/r3d18_behavior.onnx --backend onnx_cuda --source sample.mp4
python scripts/realtime.py --onnx checkpoints/exported/r3d18_behavior.onnx --backend onnx_cuda --nvdec --source "rtsp://camera-ip:554/stream"
```

### 5.2. TensorRT FP16 (tùy chọn khi máy có cài NVIDIA TensorRT)

Kiểm tra khả dụng TensorRT và biên dịch `.engine` FP16:

```powershell
python scripts/export_tensorrt.py --onnx checkpoints/exported/r3d18_behavior.onnx --check-only
python scripts/export_tensorrt.py --onnx checkpoints/exported/r3d18_behavior.onnx --output checkpoints/exported/r3d18_fp16.engine
```

*(Nếu hệ thống chưa cài `tensorrt-cu12` hoặc `trtexec`, script báo rõ lỗi `TensorRTUnavailableError` và hướng dẫn dùng `--backend onnx_cuda`, tuyệt đối không giả lập kết quả.)*

### 5.3. Giải mã Phần cứng NVDEC cho Camera RTSP

Thêm cờ `--nvdec` trong `scripts/realtime.py` hoặc `"nvdec_enabled": true` khi thêm camera qua API. Hệ thống dùng `ffmpeg -hwaccel cuda` để giải mã H.264/H.265 trên chip NVDEC của RTX 3070, tự động dọn tiến trình con khi dừng và fallback an toàn về OpenCV nếu codec không hỗ trợ NVDEC.

### 5.4. Khởi chạy Dịch vụ REST + WebSocket + gRPC + Multi-Camera cho ASP.NET Core & Angular

```powershell
python scripts/serve_api.py `
  --config configs/phase2_rtx3070.yaml `
  --weights checkpoints/best/best_model_calibrated.pth `
  --backend pytorch `
  --enable-grpc `
  --host 127.0.0.1 `
  --port 8000 `
  --grpc-port 50051
```

Hoặc chạy bằng ONNX Runtime CUDA:

```powershell
python scripts/serve_api.py `
  --config configs/phase2_rtx3070.yaml `
  --onnx checkpoints/exported/r3d18_behavior.onnx `
  --backend onnx_cuda `
  --enable-grpc
```

#### Danh sách Endpoint REST & WebSocket (CORS mặc định mở sẵn cho Angular `http://localhost:4200`):
- `GET /api/v1/health` — Trạng thái GPU, VRAM, backend, NVDEC, TensorRT và số camera đang chạy.
- `GET /api/v1/models` — Danh sách 6 kiến trúc đã đăng ký và metadata model đang nạp.
- `POST /api/v1/predict/video` — Phân tích video cục bộ (tùy chọn `roi_tracking`).
- `GET /api/v1/cameras` / `POST /api/v1/cameras` / `DELETE /api/v1/cameras/{camera_id}` — Quản lý nhiều luồng camera RTSP/NVDEC dùng chung 1 GPU runner (tự động ẩn credential RTSP).
- `GET /api/v1/events` — Truy vấn lịch sử cảnh báo đã xác nhận theo `camera_id`, `label`, `limit`.
- `WS /ws/v1/events` — Luồng WebSocket đẩy cảnh báo hành vi theo thời gian thực tới Angular Dashboard hoặc ASP.NET Core SignalR.

#### Tích hợp gRPC & Message Queue:
- Hợp đồng Proto3: `services/proto/behavior_detection.proto` (có sẵn `option csharp_namespace = "AiBehaviorDetection.Grpc.V2";` cho ASP.NET Core `Grpc.Net.Client`).
- Event Bus & Queue (`services/event_bus.py`): hỗ trợ `InMemoryEventBus`, `FileJSONLQueuePublisher` (`outputs/events/event_queue.jsonl`) và `WebhookEventPublisher` (đẩy HTTP POST không chặn về ASP.NET Core / Kafka / RabbitMQ gateway).
