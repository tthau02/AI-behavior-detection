# AGENTS.md — Hướng dẫn Kỹ thuật cho AI Agent & Kỹ sư Bảo trì

Tài liệu này mô tả các quy ước kiến trúc, quy tắc an toàn và quy trình phát triển cho dự án **AI Behavior Detection System** (Phase 1 — AI Core Local PyTorch CUDA).

## 1. Mục tiêu và Phạm vi Phase 1

- Xây dựng lõi AI nhận diện hành vi con người qua video chạy hoàn toàn **local** (PyTorch + CUDA + OpenCV + ONNX Runtime), không phụ thuộc Cloud AI API hay API Key bên thứ ba.
- Phase 1 hỗ trợ 2 lớp mặc định: `normal` và `fighting`, sử dụng kiến trúc **R3D-18** (Transfer Learning từ Kinetics-400).
- Kiến trúc phải mở rộng được thêm lớp mới (ví dụ: `falling`, `running`, `suspected_theft`, `intrusion`, `abnormal_behavior`) chỉ bằng cấu hình YAML + thư mục dataset, và mở rộng kiến trúc model mới qua `BaseVideoModel` + `ModelFactory`.
- **Ngoài phạm vi Phase 1**: Frontend, Backend API, Database, Kafka, Kubernetes, Multi-tenant, Authentication, Face Recognition, Production Multi-camera Orchestration, Cloud Deployment.

## 2. Cấu trúc Module & Nguyên tắc Thiết kế

| Thư mục | Trách nhiệm chính |
|---|---|
| `core/` | Cấu hình dataclass + YAML (`config.py`), kiểm tra GPU/CUDA/AMP (`device.py`), logging kèm ẩn credential RTSP (`logging.py`), seed/RNG (`seed.py`), hệ thống ngoại lệ (`exceptions.py`), hằng số (`constants.py`). |
| `data/` | Đọc/probe/padding video bằng OpenCV (`video_io.py`), tiền xử lý & augmentation đồng nhất theo clip (`transforms.py`), manifest & class mapping (`manifest.py`), quét/dedup/chia tập chống rò rỉ dữ liệu (`manager.py`), PyTorch lazy Dataset & DataLoader (`dataset.py`). |
| `models/` | Hợp đồng `BaseVideoModel` (`base.py`), `ModelFactory` (`factory.py`), `R3D18BehaviorModel` (`r3d18.py`), lưu/tải checkpoint atomic offline (`checkpoint.py`). |
| `training/` | `TrainingEngine` tối ưu cho RTX 3070 8GB (`engine.py`), `EarlyStopping` & `MetricsLogger` (`callbacks.py`), `ModelEvaluator` (`evaluator.py`). |
| `inference/` | Ngưỡng tin cậy/smoothing/event cooldown (`postprocess.py`), dự đoán video dài bằng sliding window (`predictor.py`), đọc stream nền giới hạn bộ đệm (`stream_reader.py`), nhận diện realtime (`realtime.py`), xuất và kiểm chứng ONNX (`onnx_exporter.py`). |
| `utils/` | SHA-256 streaming (`hashing.py`), I/O nguyên tử (`io.py`), metrics phân loại & false-alarm (`metrics.py`), ẩn mật khẩu URL (`privacy.py`), vẽ biểu đồ headless (`visualization.py`), tạo video tổng hợp chỉ dùng kiểm thử kỹ thuật (`synthetic.py`). |
| `scripts/` | Các CLI chạy trực tiếp từ thư mục gốc dự án trên Windows (`check_gpu.py`, `prepare_dataset.py`, `train.py`, `evaluate.py`, `predict.py`, `realtime.py`, `benchmark.py`, `export_onnx.py`, `smoke_test.py`). |
| `configs/` | Cấu hình YAML kế thừa (`base.yaml`, `rtx3070.yaml`, `smoke_test.yaml`). |
| `tests/` | Bộ kiểm thử Unit & Integration bằng Pytest. |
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
