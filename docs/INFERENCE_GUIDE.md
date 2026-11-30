# Hướng dẫn Suy luận Video, Realtime & Xuất ONNX

Mọi chức năng suy luận đều tải trọng số, `class_mapping` và cấu hình tiền xử lý trực tiếp từ checkpoint cục bộ (`pretrained=False`) nên hoạt động hoàn toàn **offline**, không cần Internet.

---

## 1. Dự đoán Hành vi từ Video MP4 (Sliding Window)

```powershell
python scripts/predict.py `
  --weights checkpoints/best/best_model.pth `
  --source path/to/sample.mp4 `
  --window-sec 2.0 `
  --stride-sec 1.0 `
  --threshold 0.65 `
  --output-video outputs/sample_overlay.mp4 `
  --output-json outputs/sample_result.json
```

Các thông số chính:
- `--window-sec`: Độ dài mỗi cửa sổ trượt (mặc định `2.0` giây, khớp với lúc huấn luyện).
- `--stride-sec`: Bước trượt giữa hai cửa sổ liên tiếp (mặc định `1.0` giây).
- `--threshold`: Ngưỡng điểm softmax. Nếu điểm cao nhất nhỏ hơn ngưỡng này, nhãn dự đoán sẽ chuyển sang `uncertain`.
- `--device`: `cuda` (mặc định) hoặc `cpu`.
- `--show`: Mở cửa sổ xem trực tiếp video overlay trong quá trình xuất.

Kết quả JSON trả về cho từng cửa sổ gồm: `window_index`, `start_sec`, `end_sec`, `predicted_label`, `raw_label`, `confidence`, `is_uncertain`, `probabilities`, `inference_latency_ms` cùng phần tổng kết toàn video.

> **Nhắc lại quan trọng**: `confidence` là xác suất softmax đầu ra của mô hình, **không phải** độ chính xác thực tế. Hãy luôn hiệu chỉnh `--threshold` dựa trên tập Validation trước khi triển khai.

---

## 2. Chạy Thử nghiệm Realtime (Webcam / Local Stream / Camera IP RTSP)

### 2.1. Webcam cục bộ

```powershell
python scripts/realtime.py --weights checkpoints/best/best_model.pth --source 0
```

### 2.2. File video cục bộ (giả lập stream)

```powershell
python scripts/realtime.py --weights checkpoints/best/best_model.pth --source sample.mp4
```

### 2.3. Camera IP RTSP

```powershell
python scripts/realtime.py `
  --weights checkpoints/best/best_model.pth `
  --source "rtsp://camera-ip:554/stream" `
  --ffmpeg `
  --interval 0.5 `
  --smoothing-window 3 `
  --min-consecutive 2 `
  --cooldown 10.0 `
  --save-clips
```

Nhấn `q`, `Esc` hoặc `Ctrl+C` để thoát an toàn — camera và tài nguyên GPU sẽ tự động được giải phóng trong khối `finally`.

### 2.4. Cơ chế Tối ưu & Chống Cảnh báo Nhiễu trong Realtime

- **Không chặn luồng camera**: `ThreadedStreamReader` đọc khung hình liên tục ở luồng nền vào ring buffer giới hạn (`max_buffer_frames`, mặc định 180 frame), không bao giờ để hàng đợi phình to vô hạn.
- **Lấy mẫu độc lập FPS camera**: Cửa sổ trượt lấy mẫu dựa trên dấu thời gian thực (`time.monotonic()`), đảm bảo dù camera chạy 10 FPS hay 30 FPS thì mô hình vẫn quan sát đúng khoảng `clip_duration_sec` giây gần nhất.
- **Làm mượt dự đoán (`PredictionSmoother`)**: Trung bình xác suất (`prob_average`) hoặc biểu quyết đa số (`majority_vote`) qua `smoothing_window` cửa sổ liên tiếp.
- **Xác nhận sự kiện (`EventDetector`)**: Chỉ phát cảnh báo khi hành vi xuất hiện liên tiếp ít nhất `min_consecutive_detections` lần và tôn trọng thời gian nghỉ `event_cooldown_sec`.
- **Ghi log & lưu clip sự kiện**: Sự kiện được ghi vào `outputs/events/realtime_events.jsonl`; nếu bật `--save-clips`, đoạn video sự kiện được lưu vào `outputs/events/`.
- **Bảo mật RTSP**: Không đưa thông tin đăng nhập RTSP vào Git hay file config chia sẻ; hệ thống tự động che `user:pass` thành `***:***` trong toàn bộ log và báo cáo sự kiện.
- **Read-only weights**: Chế độ realtime chạy trong `torch.inference_mode()` với `requires_grad=False`, không bao giờ cập nhật trọng số trong khi nhận diện.

---

## 3. Xuất Model sang ONNX & Kiểm chứng Sai số

```powershell
python scripts/export_onnx.py --weights checkpoints/best/best_model.pth
```

Lệnh này thực hiện:
1. Tải checkpoint hoàn toàn offline trên CPU.
2. Xuất model sang `.onnx` (mặc định `checkpoints/exported/r3d18_behavior.onnx`, hỗ trợ `dynamic_batch=True`).
3. Kiểm tra tính hợp lệ đồ thị bằng `onnx.checker.check_model`.
4. Chạy đối chiếu đầu ra giữa PyTorch và ONNX Runtime trên các batch size `[1, 2]` và kiểm tra sai số nằm trong ngưỡng `atol=1e-3, rtol=1e-3`.
5. Lưu file metadata đi kèm `checkpoints/exported/r3d18_behavior.metadata.json` chứa `class_mapping`, thông số `preprocessing` và kết quả đối chiếu sai số.

---

## 4. Benchmark Thực tế trên Phần cứng Cục bộ

```powershell
python scripts/benchmark.py `
  --weights checkpoints/best/best_model.pth `
  --onnx checkpoints/exported/r3d18_behavior.onnx `
  --device cuda `
  --batch-sizes 1 2 4
```

Báo cáo đo lường thực tế (mean/p50/p95 latency, clips/sec, peak VRAM) được lưu tại `outputs/logs/benchmark_report.json`. Lưu ý không suy diễn trực tiếp số lượng camera đồng thời từ benchmark forward-pass thuần vì thực tế còn phụ thuộc giải mã RTSP/H.264/H.265, I/O mạng và tải CPU.
