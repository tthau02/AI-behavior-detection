# AI Behavior Detection System — Phase 1 (Local PyTorch CUDA)

Hệ thống AI nhận diện hành vi con người qua video, tự huấn luyện và suy luận hoàn toàn **local** bằng PyTorch + CUDA, tối ưu cho GPU **NVIDIA RTX 3070 8GB VRAM** trên **Windows 10/11**.

- **Phase 1 Classes**: `normal`, `fighting` (hỗ trợ mở rộng thêm `falling`, `running`, `suspected_theft`, `intrusion`, `abnormal_behavior` chỉ qua cấu hình YAML và thư mục dataset).
- **Kiến trúc AI mặc định**: 3D ResNet-18 (`torchvision.models.video.r3d_18`, Transfer Learning từ Kinetics-400) thông qua `BaseVideoModel` + `ModelFactory`.
- **Không dùng Cloud AI**: Không sử dụng OpenAI/Gemini/Claude API, không dùng API Key bên thứ ba, hỗ trợ chạy hoàn toàn offline sau khi đã cài đặt dependency và pretrained weights.

> **Lưu ý quan trọng về an toàn & đánh giá thực tế**
> - Hệ thống chỉ tạo tín hiệu cảnh báo hỗ trợ **người vận hành xác minh**, không thay thế quyết định con người và không thực hiện nhận diện khuôn mặt/danh tính.
> - Điểm `confidence` là xác suất softmax của mô hình, **không đồng nghĩa** với độ chính xác thực tế ngoài hiện trường.
> - Khả năng nhận diện đánh nhau thực tế chỉ được xác nhận sau khi bạn huấn luyện trên **dataset video thật** và đánh giá trên tập **Test độc lập**.

---

## 1. Yêu cầu Phần cứng & Phần mềm

- **Hệ điều hành**: Windows 10 / 11 (64-bit)
- **CPU khuyến nghị**: Intel Core i3-12100F trở lên
- **GPU**: NVIDIA GeForce RTX 3070 (8GB VRAM) hoặc GPU NVIDIA hỗ trợ CUDA
- **NVIDIA Driver**: Bản mới tương thích CUDA 12.6+ (kiểm tra bằng `nvidia-smi`)
- **Python**: `3.11.x` (64-bit)
- **FFmpeg**: Nên cài sẵn trên `PATH` để hỗ trợ giải mã video/RTSP ổn định

---

## 2. Hướng dẫn Cài đặt Chi tiết trên Windows (PowerShell)

### Bước 1: Kiểm tra Python, NVIDIA Driver và FFmpeg

Mở PowerShell tại thư mục gốc dự án (`AI-Behavior-Detection`):

```powershell
python --version
nvidia-smi
ffmpeg -version
```

Đảm bảo:
- `python --version` trả về `Python 3.11.x`.
- `nvidia-smi` hiển thị `NVIDIA GeForce RTX 3070` và cột `CUDA Version >= 12.6`.

### Bước 2: Tạo và kích hoạt Virtual Environment (`.venv`)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

*(Nếu PowerShell chặn chạy script kích hoạt, có thể chạy tạm trong phiên hiện tại: `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` hoặc gọi trực tiếp `.\.venv\Scripts\python.exe`.)*

### Bước 3: Cài đặt PyTorch + Torchvision bản CUDA (BẮT BUỘC cài trước)

**Không** cài `torch` từ PyPI mặc định vì sẽ cài nhầm bản CPU-only. Cài bản CUDA 12.6 chính thức từ PyTorch:

```powershell
pip install -r requirements-pytorch-cu126.txt
```

### Bước 4: Cài đặt các dependency còn lại

```powershell
pip install -r requirements.txt
```

### Bước 5: Kiểm tra GPU và CUDA

```powershell
python scripts/check_gpu.py --require-cuda --test-tensor-op
```

Kết quả mong đợi phải hiển thị `CUDA Available : True`, tên GPU `NVIDIA GeForce RTX 3070`, `Total VRAM : 8191.5 MB` và `CUDA 3D-Conv FP16 : OK`.

---

## 3. Chuẩn bị Dataset Video

Đặt các video thô đã phân loại vào các thư mục theo tên lớp (không cần vẽ bounding box hay keypoints):

```text
datasets/
└── raw/
    ├── normal/
    │   ├── cam01_scene01__clip01.mp4
    │   └── cam01_scene01__clip02.mp4
    ├── fighting/
    │   ├── cam02_event05__clip01.mp4
    │   └── cam02_event05__clip02.mp4
    └── metadata.csv   (tùy chọn nhưng RẤT khuyến nghị để tránh data leakage)
```

Hệ thống hỗ trợ `.mp4`, `.avi`, `.mov`, `.mkv`, không bao giờ sửa hay xóa video gốc, tự động lọc video hỏng, phát hiện video trùng lặp bằng SHA-256 và chia tập `train / val / test` (70 / 15 / 15) theo `source_group_id`.

Chạy lệnh chuẩn bị dataset:

```powershell
python scripts/prepare_dataset.py --config configs/rtx3070.yaml
```

Chi tiết quy tắc tránh data leakage và cách mở rộng class mới xem tại [docs/DATASET_GUIDE.md](docs/DATASET_GUIDE.md).

---

## 4. Huấn luyện, Đánh giá, Suy luận & Xuất ONNX

### 4.1. Chạy Smoke Test kỹ thuật (trên video tổng hợp tạm thời)

Trước khi huấn luyện thật, có thể kiểm tra toàn bộ pipeline CPU/GPU (không tạo checkpoint giả vào `checkpoints/`):

```powershell
python scripts/smoke_test.py --device cuda
```

Hoặc kiểm tra nhanh vài batch đầu trên dataset thật của bạn trước khi train đầy đủ:

```powershell
python scripts/train.py --config configs/rtx3070.yaml --smoke-test-batches 2 --epochs 1
```

### 4.2. Huấn luyện chính thức (RTX 3070 8GB)

```powershell
python scripts/train.py --config configs/rtx3070.yaml
```

Theo dõi TensorBoard trong một cửa sổ PowerShell khác:

```powershell
tensorboard --logdir outputs/tensorboard
```

Tiếp tục huấn luyện (Resume Training) từ checkpoint mới nhất:

```powershell
python scripts/train.py --config configs/rtx3070.yaml --resume checkpoints/latest/latest_model.pth
```

Nếu thiếu VRAM hoặc lỗi DataLoader trên Windows:

```powershell
python scripts/train.py --config configs/rtx3070.yaml --batch-size 2 --num-workers 0
```

### 4.3. Đánh giá trên tập Test độc lập

```powershell
python scripts/evaluate.py --weights checkpoints/best/best_model.pth
```

Kết quả được xuất vào `outputs/evaluation/`: `evaluation_report.json`, `evaluation_summary.csv`, `per_class_metrics.csv`, `classification_report.txt`, `confusion_matrix.png` và các biểu đồ loss/accuracy.

### 4.4. Dự đoán hành vi trên Video MP4 (Offline)

```powershell
python scripts/predict.py --weights checkpoints/best/best_model.pth --source sample.mp4 --output-video outputs/sample_overlay.mp4 --output-json outputs/sample_prediction.json
```

### 4.5. Chạy Nhận diện Realtime (Webcam / Video / Camera IP RTSP)

Webcam mặc định (`0`):

```powershell
python scripts/realtime.py --weights checkpoints/best/best_model.pth --source 0
```

Camera IP RTSP (lưu ý không lưu mật khẩu RTSP vào Git; hệ thống tự động ẩn credential trong log):

```powershell
python scripts/realtime.py --weights checkpoints/best/best_model.pth --source rtsp://camera-address/stream --ffmpeg --save-clips
```

### 4.6. Xuất ONNX và Kiểm chứng Sai số (ONNX Runtime)

```powershell
python scripts/export_onnx.py --weights checkpoints/best/best_model.pth
```

### 4.7. Benchmark hiệu năng thực tế trên máy cục bộ

```powershell
python scripts/benchmark.py --weights checkpoints/best/best_model.pth --onnx checkpoints/exported/r3d18_behavior.onnx
```

---

## 5. Kiểm thử (Unit Test & Integration Test)

```powershell
pytest -v
```

---

## 6. Danh mục Tài liệu Chi tiết

- [AGENTS.md](AGENTS.md) — Quy chuẩn kỹ thuật cho Agent và lập trình viên.
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — Kiến trúc tổng thể, luồng dữ liệu và điểm mở rộng Phase 2.
- [docs/DATASET_GUIDE.md](docs/DATASET_GUIDE.md) — Chuẩn bị dữ liệu, chống Data Leakage và thêm class mới.
- [docs/TRAINING_GUIDE.md](docs/TRAINING_GUIDE.md) — Chiến lược huấn luyện tối ưu cho RTX 3070 8GB VRAM.
- [docs/INFERENCE_GUIDE.md](docs/INFERENCE_GUIDE.md) — Dự đoán video dài, realtime webcam/RTSP và xuất ONNX.
- [docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md) — Xử lý lỗi CUDA, OOM, CPU-only, video corrupt, Windows DataLoader, mất kết nối camera.
- [docs/IMPLEMENTATION_STATUS.md](docs/IMPLEMENTATION_STATUS.md) — Trạng thái triển khai, kết quả test thực tế và các hạng mục chưa kiểm chứng.
