# Hướng dẫn Huấn luyện Mô hình — Tối ưu cho RTX 3070 (8GB VRAM)

## 1. Cấu hình Khởi điểm (`configs/rtx3070.yaml`)

| Tham số | Giá trị mặc định | Mục đích |
|---|---|---|
| `model.architecture` | `r3d_18` | 3D ResNet-18 cân bằng tốt độ chính xác và tốc độ trên 8GB VRAM |
| `model.pretrained` | `true` | Transfer Learning từ trọng số Kinetics-400 |
| `preprocessing.num_frames` | `16` | 16 frame trong mỗi clip 2 giây |
| `preprocessing.image_size` | `112` | Kích thước chuẩn đầu vào của R3D-18 (`[B, 3, 16, 112, 112]`) |
| `training.batch_size` | `4` | Giữ peak VRAM ở mức an toàn (~1.0–1.5 GB trên RTX 3070) |
| `training.grad_accum_steps` | `4` | Effective batch size = `4 × 4 = 16` mà không tăng VRAM |
| `training.amp_enabled` | `true` (`float16`) | Automatic Mixed Precision tăng tốc Tensor Core và tiết kiệm VRAM |
| `training.optimizer` | `adamw` (`lr=1e-4`) | Ổn định cho fine-tuning backbone 3D CNN |
| `training.scheduler` | `cosine` (warmup 2 epoch) | Giảm dần learning rate mượt |
| `training.early_stopping_patience` | `7` | Dừng sớm khi `val_macro_f1` không cải thiện |
| `training.num_workers` | `2` | Phù hợp CPU Intel Core i3-12100F trên Windows (`spawn`) |

## 2. Quy trình Huấn luyện Đề xuất

### Bước 1: Kiểm tra GPU và Dataset

```powershell
python scripts/check_gpu.py --require-cuda --test-tensor-op
python scripts/prepare_dataset.py --config configs/rtx3070.yaml
```

### Bước 2: Chạy Smoke Test trên Dataset thật (vài batch đầu)

Kiểm tra nhanh GPU VRAM, tốc độ đọc đĩa và quá trình lưu checkpoint trước khi chạy 30 epoch:

```powershell
python scripts/train.py --config configs/rtx3070.yaml --smoke-test-batches 2 --epochs 1
```

### Bước 3: Huấn luyện đầy đủ

```powershell
python scripts/train.py --config configs/rtx3070.yaml
```

Trong quá trình huấn luyện:
- Thanh tiến trình hiển thị loss và accuracy từng batch/epoch.
- Hệ thống tự theo dõi `gpu_allocated_mb`, `gpu_reserved_mb`, `gpu_peak_allocated_mb` mà không gọi `empty_cache()` liên tục sau mỗi batch.
- Mô hình tốt nhất được chọn **duy nhất theo `val_macro_f1`** (không bao giờ dùng tập `test` trong quá trình training).
- Bạn có thể nhấn `Ctrl+C` bất cứ lúc nào để dừng an toàn: trạng thái mới nhất sẽ được lưu vào `checkpoints/latest/latest_model.pth` mà không làm hỏng `checkpoints/best/best_model.pth`.

### Bước 4: Tiếp tục Huấn luyện (Resume Training)

```powershell
python scripts/train.py --config configs/rtx3070.yaml --resume checkpoints/latest/latest_model.pth
```

Resume sẽ khôi phục đầy đủ: trọng số model, trạng thái optimizer, scheduler, AMP `GradScaler`, chỉ số epoch, `best_metric`, bộ đếm `EarlyStopping`, lịch sử metrics và RNG states.

## 3. Các Chế độ Transfer Learning & Fine-tuning

Chỉnh trong mục `model:` của file YAML:

- **Fine-tune toàn bộ từ Kinetics-400 (mặc định)**:
  `pretrained: true`, `freeze_backbone: false`, `unfreeze_layers: []`
- **Chỉ train classification head (khi dataset rất nhỏ)**:
  `pretrained: true`, `freeze_backbone: true`, `unfreeze_layers: []`
- **Fine-tune chọn lọc các tầng cuối (ví dụ `layer4` và `layer3`)**:
  `pretrained: true`, `freeze_backbone: true`, `unfreeze_layers: ["layer3", "layer4"]`
- **Huấn luyện từ đầu (Train from scratch)**:
  `pretrained: false` (hoặc truyền cờ `--no-pretrained`).

## 4. Xử lý Dataset Mất Cân Bằng

Nếu `prepare_dataset.py` cảnh báo mất cân bằng lớp (`imbalance_ratio >= 2.0`), bạn có thể bật trọng số lớp nghịch đảo tần suất trong `configs/rtx3070.yaml`:

```yaml
training:
  use_class_weights: true
  label_smoothing: 0.05
```

## 5. Theo dõi Kết quả & Đánh giá

Các file đầu ra sau khi huấn luyện:
- `checkpoints/best/best_model.pth` — Mô hình tốt nhất theo `val_macro_f1`.
- `checkpoints/latest/latest_model.pth` — Checkpoint epoch gần nhất để resume.
- `outputs/logs/training_metrics.csv`, `outputs/logs/training_metrics.json` và `outputs/logs/training_status.json`.
- `outputs/logs/training_loss.png`, `validation_loss.png`, `accuracy_chart.png`.
- **Giao diện Web theo dõi tiến trình train đơn giản (tự làm mới 2 giây, chạy 100% offline)**:

  ```powershell
  .\.venv\Scripts\python.exe scripts/training_ui.py --open-browser
  ```

  Truy cập `http://127.0.0.1:8080` để xem thanh tiến độ epoch/batch, biểu đồ Loss/Accuracy/Macro F1, Peak VRAM và log trực tiếp.
- `outputs/tensorboard/` — Xem trực quan bằng `tensorboard --logdir outputs/tensorboard`.

Đánh giá độc lập trên tập `test`:

```powershell
python scripts/evaluate.py --weights checkpoints/best/best_model.pth
```

Kiểm tra kỹ mục `false_alarm_analysis` trong `outputs/evaluation/evaluation_report.json` để đánh giá tỷ lệ cảnh báo đánh nhau sai (`false_positive_rate`, `false_discovery_rate`).
