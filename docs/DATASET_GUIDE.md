# Hướng dẫn Chuẩn bị & Quản lý Dataset

## 1. Cấu trúc Thư mục Video Thô

Bạn chỉ cần đặt video vào thư mục tương ứng với nhãn hành vi. **Không cần** gắn nhãn bounding box hay keypoints trên từng khung hình:

```text
datasets/
└── raw/
    ├── normal/
    │   ├── cam01_day1__clip01.mp4
    │   ├── cam01_day1__clip02.mp4
    │   └── office_morning__clip01.avi
    ├── fighting/
    │   ├── cam02_inc04__clip01.mp4
    │   └── cam02_inc04__clip02.mp4
    └── metadata.csv   # (Tùy chọn - Rất khuyến nghị)
```

- **Định dạng hỗ trợ**: `.mp4`, `.avi`, `.mov`, `.mkv` (không phân biệt chữ hoa/thường).
- **Bảo vệ dữ liệu gốc**: `DatasetManager` chỉ đọc video, **tuyệt đối không sửa hay xóa** file trong `datasets/raw/`.

## 2. Quy tắc Tránh Data Leakage (Rò rỉ Dữ liệu)

Trong bài toán video, sai lầm nghiêm trọng nhất là cắt 1 video dài thành nhiều clip ngắn rồi để clip 1 vào `train` và clip 2 vào `test` — khi đó mô hình chỉ học thuộc bối cảnh/ánh sáng/camera chứ không học hành vi.

Hệ thống phòng chống leakage ở **3 lớp**:

### Lớp 1: Xác định `source_group_id`

Hệ thống xác định nguồn video gốc theo thứ tự ưu tiên:

1. **File `datasets/raw/metadata.csv`** (hoặc `metadata.json`, hay đường dẫn chỉ định qua `dataset.metadata_file`):

   ```csv
   relative_path,source_group_id
   normal/clip_a.mp4,camera01_20261101
   normal/clip_b.mp4,camera01_20261101
   fighting/fight_01.mp4,camera02_incident_09
   fighting/fight_02.mp4,camera02_incident_09
   ```

2. **Quy ước đặt tên file** (mặc định regex `^(?P<group>.+?)(?:__(?:clip|seg|part)?_?|_(?:clip|seg|part)_?)\d+$`):
   - `cam01_event05__clip01.mp4` và `cam01_event05__clip02.mp4` → tự gom chung `source_group_id = cam01_event05`.
   - `street03_seg_01.mp4` và `street03_seg_02.mp4` → tự gom chung `source_group_id = street03`.

3. **Cảnh báo khi thiếu metadata nguồn**: Nếu một video không có trong `metadata.csv` và không khớp quy ước đặt tên, hệ thống gán `ungrouped::<video_id>` đồng thời **phát cảnh báo rõ ràng** trong log và trong `dataset_summary.json` rằng không thể đảm bảo các clip cùng nguồn đã được tách độc lập.

### Lớp 2: Phát hiện Video Trùng lặp bằng SHA-256

Mọi video hợp lệ đều được băm nội dung SHA-256 theo từng chunk (không tốn RAM):
- Phát hiện trùng file trong cùng một class và phát hiện **xung đột trùng file khác class** (ví dụ cùng 1 video bị đặt nhầm vào cả `normal/` và `fighting/`).
- Mặc định bật `deduplicate_by_hash: true` để loại bản sao trước khi chia tập.

### Lớp 3: Hậu kiểm Leakage tự động (`_audit_leakage`)

Sau khi chia `train / val / test` (70 / 15 / 15) với `seed: 42`, hệ thống tự động khẳng định giao của tập `source_group_id` và giao của tập `sha256` giữa 3 split đều **rỗng**. Nếu có bất kỳ vi phạm nào, hệ thống dừng ngay lập tức với `DataLeakageError`.

## 3. Chạy Lệnh Chuẩn bị Dataset

```powershell
python scripts/prepare_dataset.py --config configs/rtx3070.yaml
```

Các file được tạo tại `datasets/manifests/`:
- `dataset_manifest.json`: Danh sách đầy đủ metadata từng video, nhãn, split, `source_group_id`, SHA-256, danh sách video hỏng (`corrupted_videos`), video trùng (`duplicate_videos`), cảnh báo (`warnings`) và kết quả hậu kiểm (`leakage_audit`).
- `dataset_manifest.csv`: Bảng CSV dễ kiểm tra bằng Excel.
- `class_mapping.json`: Bảng ánh xạ `class_to_idx` và `idx_to_class` ổn định.
- `dataset_summary.json`: Thống kê tổng quan số lượng video theo class, theo split và tỷ lệ mất cân bằng (`imbalance_ratio`).

## 4. Cách Thêm Class Hành vi Mới (Không Sửa Source Code)

Ví dụ muốn mở rộng thêm `falling` và `running`:

1. Tạo thư mục `datasets/raw/falling/` và `datasets/raw/running/` và đặt video vào.
2. Cập nhật file cấu hình YAML (ví dụ `configs/rtx3070.yaml`):

   ```yaml
   dataset:
     classes:
       - normal
       - fighting
       - falling
       - running
   ```

   *(Hoặc đặt `auto_discover_classes: true` để tự động quét mọi thư mục con trong `datasets/raw/`.)*
3. Chạy lại `python scripts/prepare_dataset.py --config configs/rtx3070.yaml` rồi huấn luyện lại mô hình.

## 5. Khuyến nghị Quyền riêng tư & Bản quyền Dữ liệu

- Chỉ thu thập và sử dụng video có sự cho phép hợp pháp.
- Không thu thập thông tin nhận dạng khuôn mặt hay gắn nhãn danh tính cá nhân.
- Nếu sử dụng dataset công khai (ví dụ RWF-2000, Hockey Fight, UCF-Crime, Kinetics), hãy kiểm tra kỹ giấy phép trước khi sử dụng cho mục đích thương mại.
