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
| Bộ Unit Test & Integration Test (`tests/`) | Hoàn thành | 27/27 test case PASS (0 lỗi, 0 cảnh báo) |
| Tài liệu tiếng Việt (`README.md`, `AGENTS.md`, `docs/*.md`) | Hoàn thành | Đầy đủ hướng dẫn cài đặt, vận hành và xử lý sự cố Windows |

## 3. Hạng mục Chưa Thể Kiểm chứng (Cần Môi trường / Dữ liệu Thực tế từ Người dùng)

1. **Độ chính xác nhận diện hành vi thực tế (`normal` vs `fighting`)**:
   - Chưa có bộ dataset video đánh nhau thật trong `datasets/raw/`.
   - Toàn bộ smoke test và integration test chỉ chạy trên video tổng hợp tạm thời (`utils/synthetic.py`) và không tạo checkpoint giả trong `checkpoints/`.
2. **Tải trọng số Pretrained Kinetics-400 (`pretrained=True`) trong huấn luyện thật**:
   - Smoke test sử dụng `pretrained=False` để chạy nhanh và không tải tệp weights lớn ngoài yêu cầu. Lần chạy `train.py` chính thức đầu tiên cần Internet để Torchvision tải trọng số `R3D_18_Weights.KINETICS400_V1` về cache cục bộ, sau đó có thể chạy offline hoàn toàn.
3. **Webcam vật lý và Camera IP RTSP thật**:
   - Chưa có thiết bị webcam vật lý hay địa chỉ RTSP trực tiếp trong phiên kiểm thử này; luồng `ThreadedStreamReader` + `RealtimeDetector` đã được kiểm chứng qua file video cục bộ ở chế độ headless (`--no-display`) và unit test logic reconnect/smoothing/cooldown/credential-redaction.
4. **Cửa sổ hiển thị OpenCV GUI (`cv2.imshow`) và Ctrl+C tương tác thủ công**:
   - Chưa tương tác trực tiếp bằng giao diện người dùng thực tế trong phiên dòng lệnh tự động; logic xử lý phím `q`/`Esc`, `KeyboardInterrupt` và giải phóng tài nguyên đã được triển khai đầy đủ trong code.
5. **Tải trọng thực tế nhiều camera RTSP đồng thời**:
   - `benchmark.py` đo thời gian forward-pass thuần trên tensor đầu vào, chưa bao gồm chi phí giải mã nhiều luồng H.264/H.265 thực tế cùng lúc.
