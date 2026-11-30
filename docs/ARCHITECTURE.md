# Kiến trúc Hệ thống — AI Behavior Detection System (Phase 1)

## 1. Nguyên tắc Thiết kế

Hệ thống được xây dựng theo kiến trúc **Modular Architecture**, tách biệt rõ trách nhiệm (Separation of Concerns, Single Responsibility Principle) và **Configuration-driven Development**:

- **Không hardcode**: Đường dẫn, danh sách lớp hành vi, kích thước ảnh, số frame, siêu tham số huấn luyện và ngưỡng realtime đều được định nghĩa trong YAML (`configs/base.yaml`, `configs/rtx3070.yaml`) và kiểm tra hợp lệ bằng dataclass (`core/config.py`).
- **Dùng chung tiền xử lý**: Lớp `VideoPreprocessor` (`data/transforms.py`) được chia sẻ thống nhất giữa Training, Evaluation, Video Prediction và Realtime Inference. Tham số tiền xử lý được lưu trực tiếp bên trong mỗi checkpoint `.pth` và file `.metadata.json` đi kèm ONNX để đảm bảo tính đồng nhất khi suy luận offline.
- **Mở rộng lớp hành vi không sửa code**: Chỉ cần thêm thư mục mới trong `datasets/raw/<new_class>/` và khai báo trong `dataset.classes` (hoặc bật `auto_discover_classes: true`), hệ thống tự tạo `ClassMapping`, thay thế classification head tương ứng và cập nhật toàn bộ pipeline.
- **Mở rộng kiến trúc AI không sửa Engine**: Mọi mô hình video đều kế thừa `BaseVideoModel` (`models/base.py`) và đăng ký qua `@ModelFactory.register("<name>")` (`models/factory.py`).

## 2. Sơ đồ Kiến trúc Tổng thể

```mermaid
flowchart TD
    CFG["configs/*.yaml<br/>(base.yaml -> rtx3070.yaml)"] --> CORE["core/<br/>Config, Device/CUDA, Logging, Seed"]
    RAW["datasets/raw/<class>/"] --> DM["data/manager.py<br/>Probe, SHA-256 Dedup, Group Split"]
    DM --> MANIFEST["datasets/manifests/<br/>manifest.json, class_mapping.json"]
    MANIFEST --> DS["data/dataset.py + transforms.py<br/>Lazy Clip Loader + Shared Preprocessor"]
    DS --> TRAIN["training/engine.py<br/>AMP FP16, Grad Accum, EarlyStopping"]
    MF["models/factory.py<br/>BaseVideoModel -> R3D18BehaviorModel"] --> TRAIN
    TRAIN --> CKPT["checkpoints/{best,latest}/*.pth<br/>(Atomic Save + Metadata + RNG)"]
    CKPT --> EVAL["training/evaluator.py<br/>Metrics, False Alarm, Charts"]
    CKPT --> PRED["inference/predictor.py<br/>Sliding Window MP4 + Overlay + JSON"]
    CKPT --> RT["inference/realtime.py + stream_reader.py<br/>Ring Buffer, Time Window, Smoothing, Cooldown"]
    CKPT --> ONNX["inference/onnx_exporter.py<br/>ONNX Export + ORT Numerical Parity"]
```

## 3. Chi tiết Từng Module

### 3.1. `core/`
- `config.py`: Hệ thống cấu hình kiểu tĩnh (`AppConfig` và 11 section con), hỗ trợ kế thừa `_base_`, merge lồng nhau và kiểm tra lỗi sớm.
- `device.py`: Thực thi chính sách nghiêm ngặt về CUDA (`resolve_device` báo lỗi `CUDAUnavailableError` nếu yêu cầu `cuda` nhưng không có GPU/driver thay vì âm thầm rơi về CPU), cung cấp `amp_autocast` và `create_grad_scaler` tương thích PyTorch 2.x, và đo VRAM (`allocated`, `reserved`, `peak`).
- `logging.py`: Thiết lập log ra console và file kèm `CredentialRedactionFilter` tự động che tài khoản/mật khẩu trong URL RTSP.
- `seed.py`: Cố định random seed đa tầng (`random`, `numpy`, `torch`, `cuda`), lưu/phục hồi RNG states khi Resume Training, và cung cấp `_SeededWorkerInit` hỗ trợ pickle cho `spawn` trên Windows.

### 3.2. `data/`
- `video_io.py`: Kiểm tra video thực tế (đọc tối thiểu 1 frame thật để bắt video corrupt giả danh header hợp lệ), chuyển BGR sang RGB, lấy mẫu frame theo thời gian, đệm frame cho video ngắn (`repeat_last`, `loop`, `reflect`) và iterator sliding window không nạp toàn bộ video vào RAM.
- `transforms.py`: `VideoPreprocessor` chuẩn hóa theo Kinetics-400 (`mean=[0.43216, 0.394666, 0.37645]`, `std=[0.22803, 0.22145, 0.216989]`), đầu ra `[C, T, H, W]`. Khi `is_train=True`, tất cả tham số augmentation (scale crop, lật ngang, jitter độ sáng/tương phản/bão hòa) được sinh **một lần cho cả clip** và áp dụng nhất quán lên toàn bộ `T` frame.
- `manager.py` & `manifest.py`: Quét không phá hủy video gốc, băm SHA-256 loại bỏ trùng lặp, gom nhóm theo `source_group_id`, chia tập phân tầng theo nhóm (Stratified Group Split) và hậu kiểm chống rò rỉ (`_audit_leakage`).

### 3.3. `models/`
- `base.py`: Định nghĩa giao diện chung `BaseVideoModel`: `forward`, `freeze_backbone`, `unfreeze_backbone`, `unfreeze_layers`, `available_layer_groups`, `get_model_kwargs`, `parameter_summary`.
- `r3d18.py`: Triển khai `R3D18BehaviorModel` bọc `torchvision.models.video.r3d_18`, thay thế `fc` bằng Dropout + Linear động theo `num_classes`, hỗ trợ đóng băng/mở khóa từng tầng (`stem`, `layer1`, `layer2`, `layer3`, `layer4`, `fc`).
- `factory.py`: `ModelFactory` quản lý đăng ký kiến trúc động.
- `checkpoint.py`: Lưu nguyên tử (`.tmp` -> `os.replace`) và tải strictly-offline (`pretrained=False`) cho suy luận & đánh giá.

### 3.4. `training/`
- `engine.py`: Huấn luyện tối ưu cho RTX 3070 8GB với AMP FP16, tích lũy gradient chính xác kể cả cụm batch cuối bị lẻ, gradient clipping, LR scheduler (`cosine` có warmup, `step`, `reduce_on_plateau`), bắt `KeyboardInterrupt` an toàn, bắt `CUDAOutOfMemoryError` kèm gợi ý giảm batch size và tùy chọn retry sạch, chọn `best_model.pth` duy nhất theo `val_macro_f1`.
- `evaluator.py`: Đánh giá độc lập trong `torch.inference_mode()`, xuất JSON, CSV tổng hợp, CSV từng lớp, báo cáo phân loại, phân tích cảnh báo nhầm lớp `fighting`, ROC-AUC, confusion matrix PNG và biểu đồ lịch sử huấn luyện.

### 3.5. `inference/`
- `postprocess.py`: Ngưỡng tin cậy + trạng thái `uncertain`, `PredictionSmoother` (`prob_average` và `majority_vote`), `EventDetector` (`min_consecutive_detections` và `event_cooldown_sec`).
- `predictor.py`: Phân tích video dài bằng sliding window, vẽ overlay và xuất JSON.
- `stream_reader.py` & `realtime.py`: Kiến trúc 2 luồng tách biệt — luồng đọc camera ghi vào `deque(maxlen=max_buffer_frames)` không bao giờ bị chặn bởi suy luận GPU; luồng suy luận lấy mẫu theo **thời gian thực (monotonic timestamps)** độc lập với FPS camera, hỗ trợ reconnect theo exponential backoff và giải phóng tài nguyên an toàn khi thoát.
- `onnx_exporter.py`: Xuất ONNX ưu tiên `torch.export` (dynamo opset 18, dynamic batch), có fallback TorchScript cho bản PyTorch cũ, kiểm tra đồ thị bằng `onnx.checker` và so khớp sai số với ONNX Runtime trên nhiều batch size.

## 4. Điểm Mở rộng cho Phase 2

1. **Thêm kiến trúc mới (SlowFast, VideoMAE, X3D, MViT)**: Tạo file mới trong `models/` kế thừa `BaseVideoModel`, gắn `@ModelFactory.register("slowfast")` và đổi `model.architecture: slowfast` trong YAML.
2. **Tích hợp detector/tracker (YOLO + ByteTrack)**: Có thể bổ sung lớp tiền xử lý crop theo vùng người hoặc cụm tương tác trước khi đưa vào `VideoPreprocessor` mà không thay đổi `TrainingEngine` hay `ModelFactory`.
3. **Tích hợp Backend/Message Broker**: Module `inference/` trả về dataclass thuần (`WindowPrediction`, `AlertEvent`, `VideoPredictionResult`) dễ dàng tuần tự hóa sang JSON để đẩy vào REST API, WebSocket hoặc Kafka ở Phase 2.
