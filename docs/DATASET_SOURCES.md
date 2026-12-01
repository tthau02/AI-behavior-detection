# Nguồn Dataset Huấn luyện Đa Hành Vi

Tài liệu này ghi nhận chi tiết các bộ dữ liệu video công khai đang có trong `datasets/raw/` và kết quả kiểm toán chống rò rỉ dữ liệu (`leakage_audit`) của các manifest.

## 1. Surveillance Camera Fight Dataset (`fighting` & `normal`)

- **Nguồn**: [seymanurakti/fight-detection-surv-dataset](https://github.com/seymanurakti/fight-detection-surv-dataset)
- **Giấy phép**: MIT cho mã nguồn/tài liệu repo (video trích từ CCTV/YouTube phục vụ nghiên cứu; giữ nguyên ánh xạ nguồn `videos.txt`).
- **Đóng góp hiện có trong `datasets/raw/`**: **150** video `fighting` + **150** video `normal` (`fi001.mp4`..`fi150.mp4`, `nofi001.mp4`..`nofi150.mp4`), gắn `source_group_id` theo URL nguồn trong `datasets/raw/metadata.csv`.

## 2. Bộ Dataset Shoplifting Đa Nguồn (`menezes-luis/tcc-shoplifting`)

- **Nguồn tải về**: [menezes-luis/tcc-shoplifting](https://huggingface.co/datasets/menezes-luis/tcc-shoplifting) (tải cục bộ vào `datasets/downloads/tcc-shoplifting/`, chuẩn hóa không phá hủy file gốc bằng `scripts/stage_shoplifting_dataset.py`).
- **Thành phần chi tiết đã nạp vào `datasets/raw/`**:
  1. **DCSASS Dataset** (`DCSASS_Dataset/Shoplifting/`): **152** clip `shoplifting` + **333** clip `normal` (lấy mẫu giới hạn tối đa 12 clip `normal` / video gốc để giảm mất cân bằng; toàn bộ clip cùng video gốc `ShopliftingXXX_x264` dùng chung một `source_group_id` ở cả hai lớp để chống rò rỉ giữa `train`/`val`/`test`).
  2. **Shoplifting - MNNIT** (MNNIT Allahabad, DOI `10.17632/r3yjf35hzr`, giấy phép **CC BY 4.0**): **92** clip `shoplifting` + **90** clip `normal` (khi tạo manifest, hệ thống tự động phát hiện và loại bỏ **3** file `normal` trùng SHA-256 → còn 87 clip `normal` duy nhất).
  3. **Shoplifting Dataset 2.0**: **109** clip `shoplifting` + **85** clip `normal` + **82** clip `see and let` (*hard negative* — khách cầm hàng lên xem rồi đặt lại kệ, được gán nhãn `normal` nhằm giảm báo động giả khi khách mua sắm bình thường).
- **Lưu ý bản quyền**: Tập con MNNIT công bố theo giấy phép **CC BY 4.0**; DCSASS và Shoplifting Dataset 2.0 là tập dữ liệu nghiên cứu học thuật tổng hợp từ CCTV/UCF-Crime. Nếu triển khai thương mại, nên huấn luyện bổ sung hoặc thay thế bằng dữ liệu CCTV nội bộ đã được cấp quyền.

## 3. Kết quả Kiểm toán Manifest Thực tế

### A. Manifest 2 lớp Chuyên biệt Trộm cắp (`datasets/manifests_shoplifting/`, cấu hình `configs/shoplifting_rtx3070_to_cpu.yaml`)

| Kiểm tra | Kết quả |
|---|---:|
| Tổng file quét / video hợp lệ duy nhất | 1,093 / **1,090** |
| Video lỗi / trùng SHA-256 tự động lọc | 0 / 3 |
| Lớp `normal` (train / val / test) | 515 / 111 / 111 (**tổng 737**, 323 nhóm nguồn) |
| Lớp `shoplifting` (train / val / test) | 247 / 53 / 53 (**tổng 353**, 225 nhóm nguồn) |
| Tỷ lệ mất cân bằng (`imbalance_ratio`) | 2.09 (khuyến nghị bật `use_class_weights: true`) |
| Nhóm chưa gán nguồn (`fallback_ungrouped`) | **0** |
| Leakage audit (`group_overlaps` & `hash_overlaps`) | **Pass (`true`)** |

### B. Manifest 3 lớp Tổng hợp (`datasets/manifests_3cls/`, cấu hình `configs/multiclass_3cls_cpu.yaml`)

| Kiểm tra | Kết quả |
|---|---:|
| Tổng file quét / video hợp lệ duy nhất | 1,243 / **1,240** |
| Video lỗi / trùng SHA-256 tự động lọc | 0 / 3 |
| Lớp `normal` (train / val / test) | 515 / 111 / 111 (**tổng 737**, 323 nhóm nguồn) |
| Lớp `fighting` (train / val / test) | 104 / 23 / 23 (**tổng 150**, 43 nhóm nguồn) |
| Lớp `shoplifting` (train / val / test) | 247 / 53 / 53 (**tổng 353**, 225 nhóm nguồn) |
| Tỷ lệ mất cân bằng (`imbalance_ratio`) | 4.91 (bắt buộc bật `use_class_weights: true`) |
| Nhóm chưa gán nguồn (`fallback_ungrouped`) | **0** |
| Leakage audit (`group_overlaps` & `hash_overlaps`) | **Pass (`true`)** |

## 4. Nguồn Bổ sung Tùy chọn (`scripts/download_datasets.py`)

Ngoài bộ dữ liệu đã nạp ở trên, script `scripts/download_datasets.py` còn hỗ trợ tải bổ sung nếu cần mở rộng thêm góc quay:
- [34data/shoplifting-videos](https://huggingface.co/datasets/34data/shoplifting-videos)
- [UCF-Crime Annotated Subclips](https://huggingface.co/datasets/ertiaM/Anomaly_Detection_in_Surveillance_Videos)
