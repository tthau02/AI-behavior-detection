# Hướng dẫn Xử lý Sự cố (Troubleshooting — Windows & RTX 3070)

## 1. Lỗi `CUDAUnavailableError` (CUDA unavailable)

**Triệu chứng**: Khi chạy `train.py`, `evaluate.py` hoặc `predict.py` với `device: cuda`, hệ thống báo lỗi `CUDAUnavailableError: CUDA was explicitly requested ('cuda') but is unavailable. Refusing to fall back silently to CPU.`

**Nguyên nhân & Cách khắc phục**:
1. Chạy `nvidia-smi` trong PowerShell:
   - Nếu `nvidia-smi` không nhận diện được GPU hoặc báo lỗi: cài/cập nhật **NVIDIA Game Ready / Studio Driver** chính thức cho RTX 3070 trên Windows, sau đó khởi động lại máy.
2. Chạy `python scripts/check_gpu.py`:
   - Nếu thấy `CUDA Built Version : NONE (CPU-only build!)`, xem mục 3 bên dưới.
3. Nếu bạn cố tình muốn test trên CPU (không có GPU), truyền rõ ràng `--device cpu`.

## 2. Lỗi `CUDAOutOfMemoryError` (CUDA Out of Memory trên 8GB VRAM)

**Triệu chứng**: Huấn luyện dừng và báo lỗi `CUDA Out of Memory` kèm thông số `allocated_mb / reserved_mb / peak_mb`.

**Cách khắc phục**:
1. Đóng các ứng dụng chiếm nhiều VRAM trên Windows (game, trình duyệt nhiều tab tăng tốc phần cứng, ứng dụng AI nền khác) — kiểm tra bằng `nvidia-smi`.
2. Giảm `batch_size` từ `4` xuống `2` hoặc `1` và giữ effective batch size bằng cách tăng `grad_accum_steps`:

   ```powershell
   python scripts/train.py --config configs/rtx3070.yaml --batch-size 2
   # hoặc
   python scripts/train.py --config configs/rtx3070.yaml --batch-size 1
   ```

3. Có thể bật tùy chọn tự động hạ batch size sạch khi OOM:

   ```powershell
   python scripts/train.py --config configs/rtx3070.yaml --auto-retry-oom
   ```

4. Đảm bảo `training.amp_enabled: true` và `training.amp_dtype: float16` đang được bật trong `configs/rtx3070.yaml`.

## 3. Cài nhầm PyTorch bản CPU-only

**Triệu chứng**: `python scripts/check_gpu.py` hiển thị `PyTorch : 2.x.x+cpu` hoặc `CUDA Built Version : NONE`.

**Cách khắc phục**:
Gỡ bỏ bản CPU và cài lại từ index CUDA 12.6 chính thức trong `.venv`:

```powershell
pip uninstall -y torch torchvision
pip install -r requirements-pytorch-cu126.txt
python scripts/check_gpu.py --require-cuda --test-tensor-op
```

## 4. Video bị lỗi hoặc không có frame (`CorruptedVideoError`)

**Triệu chứng**: `prepare_dataset.py` ghi nhận video vào mục `corrupted_videos`, hoặc `predict.py` báo không giải mã được video.

**Cách khắc phục**:
1. Kiểm tra danh sách chi tiết tại trường `corrupted_videos` trong `datasets/manifests/dataset_manifest.json`.
2. Kiểm tra lại video bằng FFmpeg:

   ```powershell
   ffmpeg -v error -i broken.mp4 -f null -
   ```

3. Nếu container bị hỏng header nhưng luồng hình ảnh còn tốt, chuyển mã lại bằng FFmpeg sang H.264 MP4 chuẩn (lưu ra bản mới, không ghi đè gốc nếu chưa sao lưu):

   ```powershell
   ffmpeg -i broken.mp4 -c:v libx264 -pix_fmt yuv420p -an fixed.mp4
   ```

## 5. Lỗi `DataLoader` trên Windows (`RuntimeError`, `BrokenPipeError`, treo worker)

**Nguyên nhân**: Windows dùng cơ chế `spawn` thay vì `fork` khi tạo tiến trình con; đôi khi thiếu RAM hệ thống hoặc xung đột codec OpenCV giữa nhiều worker.

**Cách khắc phục**:
1. Giảm `num_workers` xuống `0` (chạy trên main process, ổn định tuyệt đối trên Windows):

   ```powershell
   python scripts/train.py --config configs/rtx3070.yaml --num-workers 0
   ```

2. Hoặc chỉnh trong `configs/rtx3070.yaml`:

   ```yaml
   training:
     num_workers: 0
     persistent_workers: false
   ```

3. Khi viết script tùy biến gọi `DataLoader`, luôn bọc điểm vào trong `if __name__ == "__main__":`.

## 6. Lỗi `CheckpointError` (Missing hoặc Corrupt Checkpoint)

**Triệu chứng**: `evaluate.py`, `predict.py`, `realtime.py` hoặc `export_onnx.py` báo `Checkpoint file not found: 'checkpoints/best/best_model.pth'`.

**Nguyên nhân & Cách khắc phục**:
- Dự án **không tạo checkpoint giả**. Bạn phải chạy `prepare_dataset.py` và `train.py` trên dữ liệu thật trước để sinh `checkpoints/best/best_model.pth`.
- Kiểm tra lại đường dẫn truyền vào `--weights`.
- Nếu máy bị mất điện giữa chừng khi lưu file, kiểm tra `checkpoints/latest/latest_model.pth` hoặc checkpoint theo epoch (nếu bật `save_epoch_checkpoints: true`). Hệ thống dùng cơ chế ghi nguyên tử `.tmp -> os.replace` nên hiếm khi hỏng checkpoint cũ.

## 7. Mất cân bằng Dataset (`Class imbalance detected`)

**Triệu chứng**: `prepare_dataset.py` cảnh báo `imbalance_ratio >= 2.0` (ví dụ quá nhiều video `normal` nhưng quá ít video `fighting`).

**Cách khắc phục**:
1. Ưu tiên thu thập thêm video thực tế đa dạng góc máy/ánh sáng cho lớp thiểu số.
2. Bật trọng số lớp trong `configs/rtx3070.yaml`:

   ```yaml
   training:
     use_class_weights: true
   ```

3. Theo dõi sát `val_macro_f1` và báo cáo `per_class_metrics.csv` thay vì chỉ nhìn `accuracy` (vì `accuracy` có thể cao giả tạo khi dữ liệu mất cân bằng).

## 8. Mất kết nối Camera / RTSP (`StreamConnectionError`, gián đoạn luồng)

**Triệu chứng**: Luồng RTSP không mở được hoặc bị ngắt giữa chừng.

**Cách khắc phục**:
1. Kiểm tra camera bằng FFmpeg/OpenCV từ cùng máy Windows (đảm bảo tường lửa mở cổng `554` và URL RTSP đúng).
2. Thêm cờ `--ffmpeg` khi chạy `scripts/realtime.py` để ép dùng backend `CAP_FFMPEG`.
3. Hệ thống đã tích hợp tự động reconnect với exponential backoff (`reconnect_delay_sec` → `max_reconnect_delay_sec`); theo dõi trường `reconnect_count` trong log.
4. Nếu RTSP yêu cầu xác thực, truyền qua biến môi trường tại phiên PowerShell thay vì lưu cứng vào file git:

   ```powershell
   $env:RTSP_URL = "rtsp://user:pass@192.168.1.10:554/stream"
   python scripts/realtime.py --weights checkpoints/best/best_model.pth --source $env:RTSP_URL --ffmpeg
   ```

5. Với webcam Windows bị ứng dụng khác chiếm quyền (Zoom/Teams/OBS), đóng ứng dụng đó hoặc thử `--source 1`.
