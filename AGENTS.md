# AGENTS.md — Hướng dẫn Kỹ thuật cho AI Agent & Kỹ sư Bảo trì

Tài liệu này mô tả các quy ước kiến trúc, **model chuẩn cần dùng khi triển khai/kiểm thử trên máy công ty (CPU)**, quy tắc an toàn và quy trình phát triển cho dự án **AI Behavior Detection System** (Phase 1 AI Core + Phase 2 Calibration, Multi-Architecture, Tracking ROI, ONNX INT8 CPU Optimization, GPU Acceleration & Service Integration).

---

## 1. Mục tiêu và Phạm vi (Phase 1 + Phase 2)

- Xây dựng lõi AI nhận diện hành vi con người qua video chạy hoàn toàn **local** (PyTorch + CUDA/CPU + OpenCV + ONNX Runtime + FFmpeg NVDEC), không phụ thuộc Cloud AI API hay API Key bên thứ ba.
- **2 hành vi cảnh báo đang triển khai song song trên cùng 1 camera**:
  1. `fighting` — đánh nhau, xô xát.
  2. `shoplifting` — lấy trộm đồ, bỏ sản phẩm vào túi quần/áo, cất giấu sản phẩm trưng bày.
  - Kèm lớp nền `normal` (bao gồm cả mẫu *hard negative* `see and let` — cầm đồ lên xem rồi đặt lại kệ).
  - Kiến trúc cho phép mở rộng thêm lớp mới (`falling`, `running`, `intrusion`, `abnormal_behavior`) chỉ bằng cấu hình YAML + thư mục dataset.
- **Kiến trúc model đã đăng ký trong `ModelFactory`**: `r3d_18`, `r2plus1d_18`, `swin3d_t`, `x3d_m`, `slowfast_r50`, `videomae`.
- **Tính năng Phase 2 đã tích hợp**:
  - Calibration (`TemperatureScaler` + tối ưu `confidence_threshold` theo giới hạn FPR chỉ trên tập `val`).
  - Lượng tử hóa **ONNX INT8 Static QDQ** (`inference/quantizer.py`, `scripts/quantize_onnx.py`) và xuất checkpoint slim FP16 (`export_inference_checkpoint`) giúp giảm dung lượng tới **12×** (`379.7 MB` → `31.8 MB`) và tăng tốc CPU **~4×** so với PyTorch CPU.
  - Tối ưu realtime cho CPU không có GPU: suy luận luồng nền không chặn khung hình (`async_inference`), cổng chuyển động bỏ qua cảnh đứng yên (`motion_gate_threshold`), làm mượt phản ứng nhanh (`smoothing_method: ema`), tăng tốc YOLO ROI (`detect_stride: 4`), và chỉnh đúng số nhân vật lý (`cpu_threads`).
  - Person Detection (YOLO / Motion fallback) + ByteTrack 2 giai đoạn + khoanh vùng cụm tương tác ROI (`tracking/`).
  - Tăng tốc ONNX Runtime (`CPUExecutionProvider` / `CUDAExecutionProvider`), TensorRT FP16 (khi có TensorRT), và giải mã FFmpeg NVDEC (`-hwaccel cuda`).
  - Dịch vụ tích hợp FastAPI REST/WebSocket, gRPC, EventBus/Message Queue và `MultiCameraOrchestrator` (`services/`) sẵn sàng kết nối ASP.NET Core Backend và Angular Dashboard.
- **Không triển khai / Quy tắc bất biến**: Tuyệt đối không triển khai nhận diện khuôn mặt hay danh tính cá nhân, không hardcode credential RTSP, không tạo checkpoint giả hay giả lập kết quả TensorRT/ONNX.

---

## 2. Model Mặc định & Hướng dẫn Chạy trên Máy Công ty (CPU Intel Core i5-10400)

> **CHỈ DẪN BẮT BUỘC CHO AI AGENT KHI LÀM VIỆC TRÊN MÁY CÔNG TY (CPU-ONLY, KHÔNG CÓ GPU):**
> Khi chạy test camera, đánh giá video thực tế, dựng service hoặc tối ưu pipeline trên máy công ty (**Intel Core i5-10400 — 6 nhân / 12 luồng**), **LUÔN ƯU TIÊN DÙNG BỘ MODEL 3 LỚP ONNX INT8** dưới đây.

### 2.1. Bộ file model & cấu hình chuẩn (đã có sẵn trong Git trên nhánh `shoplifting`)

| Thành phần | Đường dẫn chuẩn | Vai trò |
|---|---|---|
| **Model ONNX INT8 (31.78 MB)** | `checkpoints/exported/multiclass_3cls_int8.onnx` | Model chính 3 lớp (`normal`, `fighting`, `shoplifting`), đã train trên RTX 3070, calibrate và nén INT8 Static QDQ. |
| **Metadata đi kèm (4 KB)** | `checkpoints/exported/multiclass_3cls_int8.metadata.json` | **Bắt buộc đặt cùng thư mục với file `.onnx`** — chứa `classes`, cấu hình tiền xử lý (`16×128×128`, `3.0s`), `temperature = 1.669931` và `recommended_confidence_threshold = 0.56`. |
| **Cấu hình CPU i5-10400** | `configs/multiclass_3cls_rtx3070_to_cpu.yaml` | Cấu hình sẵn `backend: onnx_cpu`, `device: cpu`, `cpu_threads: 6`, `clip_duration_sec: 3.0`, `confidence_threshold: 0.56`, `async_inference: true`, `motion_gate_threshold: 2.0`, `smoothing_method: ema`, `detect_stride: 4`, `alert_classes: [fighting, shoplifting]`. |

### 2.2. Những file KHÔNG dùng trên máy công ty

- **KHÔNG dùng** `checkpoints/best/best_model.pth` (379.7 MB) hoặc `checkpoints/best/best_model_slim_fp16.pth` (63.3 MB): đó là model **cũ chỉ có 2 lớp `normal + fighting`**, không có `shoplifting`.
- **KHÔNG chạy PyTorch CPU (`.pth`)** làm mặc định khi đã có `multiclass_3cls_int8.onnx`: PyTorch CPU chậm hơn **~4×** (~600 ms/clip) so với ONNX Runtime INT8 (~127–164 ms/clip).

### 2.3. Chỉ số thực nghiệm đã kiểm chứng của `multiclass_3cls_int8.onnx`

Đo trực tiếp trên **187 video tập `test` độc lập** (`leakage_audit: PASS`, không rò rỉ dữ liệu):
- **Accuracy**: `80.21%` (hao hụt so với PyTorch GPU FP32 379.7 MB: **0.00%**) | **Macro F1**: `0.7851` | **Macro ROC-AUC**: `0.8792`.
- **`fighting`**: Precision `83.33%`, Recall `86.96%`, **F1 = `0.8511`**.
- **`shoplifting`**: Precision **`82.86%`** (`FPR = 4.48%`, rất ít báo động giả), Recall `54.72%`, F1 = `0.6591` (nhầm lẫn chéo `fighting ↔ shoplifting`: **0**).
- **Tốc độ CPU (6 threads, `16×128×128`)**: trung vị `163.9 ms/clip` (realtime luồng nền trung bình **`127.2 ms`**, giữ được ~22 FPS hiển thị).

### 2.4. Lệnh chạy chuẩn trên máy công ty (Intel Core i5-10400)

```powershell
# 1. Test realtime với webcam USB (source 0) hoặc thay 0 bằng URL RTSP camera cửa hàng
.\.venv\Scripts\python.exe scripts/realtime.py --config configs/multiclass_3cls_rtx3070_to_cpu.yaml --backend onnx_cpu --onnx checkpoints/exported/multiclass_3cls_int8.onnx --device cpu --source 0 --save-clips

# 2. Nếu camera gắn cao / góc rộng (người đứng xa kệ trưng bày), bật ROI crop sát người (stride=4 cho CPU)
.\.venv\Scripts\python.exe scripts/realtime.py --config configs/multiclass_3cls_rtx3070_to_cpu.yaml --backend onnx_cpu --onnx checkpoints/exported/multiclass_3cls_int8.onnx --device cpu --source 0 --roi-tracking --save-clips

# 3. Kiểm thử trên một file video đã quay sẵn tại công ty
.\.venv\Scripts\python.exe scripts/predict.py --config configs/multiclass_3cls_rtx3070_to_cpu.yaml --backend onnx_cpu --onnx checkpoints/exported/multiclass_3cls_int8.onnx --device cpu --source path/to/camera_test.mp4

# 4. Chạy dịch vụ REST/WebSocket (tích hợp Backend / Dashboard) trên CPU
.\.venv\Scripts\python.exe scripts/serve_api.py --config configs/multiclass_3cls_rtx3070_to_cpu.yaml --backend onnx_cpu --onnx checkpoints/exported/multiclass_3cls_int8.onnx --device cpu
```

### 2.5. Quy trình tinh chỉnh thực tế tại camera công ty (không cần sửa kiến trúc)

1. **Tinh chỉnh độ nhạy tức thì qua CLI/YAML**:
   - Nếu thấy sót cảnh lấy đồ ở góc quay thực tế: thử hạ nhẹ `--threshold 0.48` hoặc bật `--roi-tracking` để crop sát người đứng trước kệ.
   - Nếu thấy báo động giả khi khách chỉ cầm xem rồi đặt lại: tăng `--threshold 0.60`–`0.65` hoặc tăng `--min-consecutive 3`.
   - Nếu CPU trên máy công ty bị tải cao khi chạy nhiều tác vụ nền: tăng `--interval 0.5` hoặc điều chỉnh `acceleration.cpu_threads` / `realtime.cpu_threads` (mặc định `6`, có thể hạ `4` nếu máy vừa chạy AI vừa dùng tác vụ khác).
2. **Nâng cao Recall `shoplifting` cho đúng góc camera cửa hàng**:
   - Quay bổ sung **30–50 clip ngắn** ngay tại góc camera công ty (gồm cả hành vi bỏ hàng vào túi/áo lẫn hành vi cầm xem rồi đặt lại).
   - Mang về máy huấn luyện có **RTX 3070**, nạp vào `datasets/raw/` kèm `source_group_id`, chạy lại `prepare_dataset.py` → `train.py` (`--init-weights` hoặc train mới) → `evaluate.py` → `calibrate.py` → `quantize_onnx.py` để cập nhật file `multiclass_3cls_int8.onnx` mới.

---

## 3. Cấu trúc Module & Nguyên tắc Thiết kế

| Thư mục | Trách nhiệm chính |
|---|---|
| `core/` | Cấu hình dataclass + YAML (`config.py`), kiểm tra GPU/CUDA/AMP/CPU threads (`device.py`), logging kèm ẩn credential RTSP (`logging.py`), seed/RNG (`seed.py`), hệ thống ngoại lệ (`exceptions.py`), hằng số (`constants.py`). |
| `data/` | Đọc/probe/padding video bằng OpenCV (`video_io.py`), tiền xử lý & augmentation đồng nhất theo clip (`transforms.py`), manifest & class mapping (`manifest.py`), quét/dedup/chia tập chống rò rỉ dữ liệu (`manager.py`), PyTorch lazy Dataset & DataLoader (`dataset.py`). |
| `models/` | Hợp đồng `BaseVideoModel` (`base.py`), `ModelFactory` (`factory.py`), `R3D18BehaviorModel` (`r3d18.py`), `R2Plus1D18` & `Swin3D-T` (`torchvision_video.py`), `X3D-M` (`x3d.py`), `SlowFast-R50` (`slowfast.py`), `VideoMAE` (`videomae.py`), lưu/tải checkpoint atomic offline & xuất slim checkpoint (`checkpoint.py`). |
| `training/` | `TrainingEngine` tối ưu cho RTX 3070 8GB (`engine.py`), `EarlyStopping` & `MetricsLogger` (`callbacks.py`), `ModelEvaluator` (`evaluator.py`), `TemperatureScaler` & `ModelCalibrator` (`calibration.py`). |
| `tracking/` | Person detection ẩn danh (`detector.py`), ByteTrack 2 giai đoạn (`bytetrack.py`), gom cụm tương tác & cắt ROI clip có `detect_stride` (`roi.py`), phân tích bổ trợ hành vi tư thế (`pose_behavior.py`). |
| `inference/` | Ngưỡng tin cậy/smoothing (gồm `ema`)/event cooldown (`postprocess.py`), bộ chạy tăng tốc PyTorch/ORT-CPU/ORT-CUDA/TensorRT (`accelerators.py`), lượng tử hóa ONNX INT8 Static QDQ (`quantizer.py`), dự đoán video sliding window + ROI (`predictor.py`), đọc stream nền giới hạn bộ đệm + NVDEC (`stream_reader.py`), nhận diện realtime có `async_inference` & `motion_gate` (`realtime.py`), xuất & kiểm chứng ONNX (`onnx_exporter.py`). |
| `services/` | EventBus/Queue/Webhook (`event_bus.py`), điều phối đa camera dùng chung runner (`camera_manager.py`), FastAPI REST + WebSocket (`api.py`), gRPC server/client & hợp đồng `.proto` (`grpc_service.py`, `proto/behavior_detection.proto`). |
| `utils/` | SHA-256 streaming (`hashing.py`), I/O nguyên tử (`io.py`), metrics phân loại & false-alarm (`metrics.py`), ẩn mật khẩu URL (`privacy.py`), vẽ biểu đồ headless (`visualization.py`), tạo video tổng hợp chỉ dùng kiểm thử kỹ thuật (`synthetic.py`). |
| `scripts/` | Các CLI chạy trực tiếp từ thư mục gốc trên Windows (`check_gpu.py`, `stage_shoplifting_dataset.py`, `prepare_dataset.py`, `train.py`, `evaluate.py`, `calibrate.py`, `compare_models.py`, `predict.py`, `realtime.py`, `benchmark.py`, `export_onnx.py`, `quantize_onnx.py`, `export_tensorrt.py`, `serve_api.py`, `smoke_test.py`). |
| `configs/` | Cấu hình YAML kế thừa (`base.yaml`, `rtx3070.yaml`, `phase2_rtx3070.yaml`, `shoplifting_rtx3070_to_cpu.yaml`, **`multiclass_3cls_rtx3070_to_cpu.yaml`**, `cpu.yaml`, `phase2_cpu.yaml`, `smoke_test.yaml`). |
| `tests/` | Bộ kiểm thử Unit & Integration Phase 1 + Phase 2 + Quantization/CPU bằng Pytest. |
| `docs/` | Tài liệu kỹ thuật tiếng Việt đầy đủ (bao gồm `docs/DATASET_SOURCES.md`). |

---

## 4. Quy tắc Bắt buộc Khi Sửa đổi Source Code

1. **Ngôn ngữ**:
   - Tên file, class, function, biến, comment kỹ thuật trong code dùng **tiếng Anh**, có đầy đủ Python type hints.
   - Tài liệu trong `README.md`, `AGENTS.md`, `docs/*.md` viết bằng **tiếng Việt**.
2. **Không hardcode**: Không hardcode đường dẫn, danh sách class hay hyperparameters trong logic nghiệp vụ; mọi cấu hình phải đi qua `AppConfig` và YAML.
3. **Nghiêm ngặt về CUDA**: Khi `device` là `"cuda"` hoặc `"cuda:0"`, tuyệt đối không âm thầm fallback sang CPU nếu CUDA không khả dụng; phải báo lỗi `CUDAUnavailableError`. Trên máy công ty không có GPU, luôn truyền tường minh `--device cpu --backend onnx_cpu` (hoặc dùng config CPU).
4. **Offline-first khi Inference/Resume**: Khi load checkpoint qua `load_model_for_inference` hoặc `--resume`, luôn khởi tạo model với `pretrained=False` để không bắt buộc tải weights từ Internet.
5. **Chống Data Leakage**:
   - Không bao giờ sử dụng tập `test` để chọn `best_model.pth` hay điều chỉnh hyperparameter.
   - Mọi clip có cùng `source_group_id` hoặc trùng SHA-256 tuyệt đối không được nằm ở hai split khác nhau.
   - Không bao giờ sửa hoặc xóa file gốc trong `datasets/raw/`.
6. **Chính trực kỹ thuật**:
   - Không tạo checkpoint giả, không giả lập kết quả ONNX parity, không báo cáo accuracy/benchmark khi chưa chạy thực tế.
   - Phân biệt rạch ròi giữa dữ liệu tổng hợp (`utils/synthetic.py` — chỉ dùng kiểm thử kỹ thuật) và dataset hành vi thực tế.
7. **Quyền riêng tư & An toàn**:
   - Không triển khai nhận diện khuôn mặt hay danh tính cá nhân.
   - Tuyệt đối không ghi username/password của RTSP URL vào Git hoặc file log (luôn đi qua `utils.privacy.redact_stream_url` và `CredentialRedactionFilter`).
   - Mọi cảnh báo hành vi chỉ có tính chất hỗ trợ người vận hành xác minh.

---

## 5. Lệnh Kiểm chứng Chuẩn cho Agent

### Trên máy huấn luyện có GPU (NVIDIA RTX 3070)

Trước khi kết thúc thay đổi code, luôn chạy đủ 4 lệnh:

```powershell
.\.venv\Scripts\python.exe scripts/check_gpu.py --require-cuda
.\.venv\Scripts\python.exe -m pytest -v
.\.venv\Scripts\python.exe scripts/smoke_test.py --device cuda
.\.venv\Scripts\python.exe scripts/smoke_test.py --device cpu
```

### Trên máy công ty chỉ có CPU (Intel Core i5-10400, không có NVIDIA GPU)

Không chạy cờ `--require-cuda` hay `--device cuda`; thay vào đó kiểm chứng bằng:

```powershell
.\.venv\Scripts\python.exe scripts/check_gpu.py
.\.venv\Scripts\python.exe -m pytest -v
.\.venv\Scripts\python.exe scripts/smoke_test.py --device cpu
```
