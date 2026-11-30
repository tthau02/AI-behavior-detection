# AGENTS.md — Hướng dẫn Kỹ thuật cho AI Agent & Kỹ sư Bảo trì

Tài liệu này mô tả các quy ước kiến trúc, quy tắc an toàn và quy trình phát triển cho dự án **AI Behavior Detection System** (Phase 1 AI Core + Phase 2 Calibration, Multi-Architecture, Tracking ROI, GPU Acceleration & Service Integration).

## 1. Mục tiêu và Phạm vi (Phase 1 + Phase 2)

- Xây dựng lõi AI nhận diện hành vi con người qua video chạy hoàn toàn **local** (PyTorch + CUDA + OpenCV + ONNX Runtime GPU + FFmpeg NVDEC), không phụ thuộc Cloud AI API hay API Key bên thứ ba.
- Hỗ trợ 2 lớp mặc định (`normal`, `fighting`) và mở rộng sang nhiều lớp (`falling`, `running`, `suspected_theft`, `intrusion`, `abnormal_behavior`) chỉ bằng cấu hình YAML + thư mục dataset.
- **Kiến trúc model đã đăng ký trong `ModelFactory`**: `r3d_18`, `r2plus1d_18`, `swin3d_t`, `x3d_m`, `slowfast_r50`, `videomae`.
- **Tính năng Phase 2 đã tích hợp**:
  - Calibration (`TemperatureScaler` + tối ưu `confidence_threshold` theo giới hạn FPR chỉ trên tập `val`).
  - Person Detection (YOLO / Motion fallback) + ByteTrack 2 giai đoạn + khoanh vùng cụm tương tác ROI (`tracking/`).
  - Tăng tốc ONNX Runtime CUDA (`CUDAExecutionProvider`), TensorRT FP16 builder/runner (khi có TensorRT), và giải mã FFmpeg NVDEC (`-hwaccel cuda`).
  - Dịch vụ tích hợp FastAPI REST/WebSocket, gRPC, EventBus/Message Queue và `MultiCameraOrchestrator` (`services/`) sẵn sàng kết nối ASP.NET Core Backend và Angular Dashboard.
- **Không triển khai / Quy tắc bất biến**: Tuyệt đối không triển khai nhận diện khuôn mặt hay danh tính cá nhân, không hardcode credential RTSP, không tạo checkpoint giả hay giả lập kết quả TensorRT/ONNX.

## 2. Cấu trúc Module & Nguyên tắc Thiết kế

| Thư mục | Trách nhiệm chính |
|---|---|
| `core/` | Cấu hình dataclass + YAML (`config.py`), kiểm tra GPU/CUDA/AMP (`device.py`), logging kèm ẩn credential RTSP (`logging.py`), seed/RNG (`seed.py`), hệ thống ngoại lệ (`exceptions.py`), hằng số (`constants.py`). |
| `data/` | Đọc/probe/padding video bằng OpenCV (`video_io.py`), tiền xử lý & augmentation đồng nhất theo clip (`transforms.py`), manifest & class mapping (`manifest.py`), quét/dedup/chia tập chống rò rỉ dữ liệu (`manager.py`), PyTorch lazy Dataset & DataLoader (`dataset.py`). |
| `models/` | Hợp đồng `BaseVideoModel` (`base.py`), `ModelFactory` (`factory.py`), `R3D18BehaviorModel` (`r3d18.py`), `R2Plus1D18` & `Swin3D-T` (`torchvision_video.py`), `X3D-M` (`x3d.py`), `SlowFast-R50` (`slowfast.py`), `VideoMAE` (`videomae.py`), lưu/tải checkpoint atomic offline (`checkpoint.py`). |
| `training/` | `TrainingEngine` tối ưu cho RTX 3070 8GB (`engine.py`), `EarlyStopping` & `MetricsLogger` (`callbacks.py`), `ModelEvaluator` (`evaluator.py`), `TemperatureScaler` & `ModelCalibrator` (`calibration.py`). |
| `tracking/` | Person detection ẩn danh (`detector.py`), ByteTrack 2 giai đoạn (`bytetrack.py`), gom cụm tương tác & cắt ROI clip (`roi.py`). |
| `inference/` | Ngưỡng tin cậy/smoothing/event cooldown (`postprocess.py`), bộ chạy tăng tốc PyTorch/ORT-CUDA/TensorRT (`accelerators.py`), dự đoán video sliding window + ROI (`predictor.py`), đọc stream nền giới hạn bộ đệm + NVDEC (`stream_reader.py`), nhận diện realtime (`realtime.py`), xuất & kiểm chứng ONNX (`onnx_exporter.py`). |
| `services/` | EventBus/Queue/Webhook (`event_bus.py`), điều phối đa camera dùng chung GPU runner (`camera_manager.py`), FastAPI REST + WebSocket (`api.py`), gRPC server/client & hợp đồng `.proto` (`grpc_service.py`, `proto/behavior_detection.proto`). |
| `utils/` | SHA-256 streaming (`hashing.py`), I/O nguyên tử (`io.py`), metrics phân loại & false-alarm (`metrics.py`), ẩn mật khẩu URL (`privacy.py`), vẽ biểu đồ headless (`visualization.py`), tạo video tổng hợp chỉ dùng kiểm thử kỹ thuật (`synthetic.py`). |
| `scripts/` | Các CLI chạy trực tiếp từ thư mục gốc trên Windows (`check_gpu.py`, `prepare_dataset.py`, `train.py`, `evaluate.py`, `calibrate.py`, `compare_models.py`, `predict.py`, `realtime.py`, `benchmark.py`, `export_onnx.py`, `export_tensorrt.py`, `serve_api.py`, `smoke_test.py`). |
| `configs/` | Cấu hình YAML kế thừa (`base.yaml`, `rtx3070.yaml`, `phase2_rtx3070.yaml`, `smoke_test.yaml`). |
| `tests/` | Bộ kiểm thử Unit & Integration Phase 1 + Phase 2 bằng Pytest. |
| `docs/` | Tài liệu kỹ thuật tiếng Việt đầy đủ. |

## 3. Quy tắc Bắt buộc Khi Sửa đổi Source Code

1. **Ngôn ngữ**:
   - Tên file, class, function, biến, comment kỹ thuật trong code dùng **tiếng Anh**, có đầy đủ Python type hints.
   - Tài liệu trong `README.md`, `AGENTS.md`, `docs/*.md` viết bằng **tiếng Việt**.
2. **Không hardcode**: Không hardcode đường dẫn, danh sách class hay hyperparameters trong logic nghiệp vụ; mọi cấu hình phải đi qua `AppConfig` và YAML.
3. **Nghiêm ngặt về CUDA**: Khi `device` là `"cuda"` hoặc `"cuda:0"`, tuyệt đối không âm thầm fallback sang CPU nếu CUDA không khả dụng; phải báo lỗi `CUDAUnavailableError`.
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

## 4. Lệnh Kiểm chứng Chuẩn cho Agent

Trước khi kết thúc thay đổi code, luôn chạy:

```powershell
.\.venv\Scripts\python.exe scripts/check_gpu.py --require-cuda
.\.venv\Scripts\python.exe -m pytest -v
.\.venv\Scripts\python.exe scripts/smoke_test.py --device cuda
.\.venv\Scripts\python.exe scripts/smoke_test.py --device cpu
```
