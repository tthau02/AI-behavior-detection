# Nguồn Dataset Huấn luyện Đa Hành Vi

## 1. Surveillance Camera Fight Dataset (Bạo lực / Xô xát & Bình thường)
- Nguồn: [seymanurakti/fight-detection-surv-dataset](https://github.com/seymanurakti/fight-detection-surv-dataset)
- Giấy phép phần mềm & tài liệu repo: MIT (video được cắt từ nội dung CCTV/YouTube phục vụ nghiên cứu; giữ nguyên thuộc tính nguồn `videos.txt`).
- Đóng góp vào `datasets/raw/`: **150** video `fighting` + **150** video `normal` với `source_group_id` theo URL nguồn trong `videos.txt`.

## 2. Retail Shoplifting Video Dataset (`34data/shoplifting-videos` trên Hugging Face)
- Nguồn: [34data/shoplifting-videos](https://huggingface.co/datasets/34data/shoplifting-videos)
- Đóng góp vào `datasets/raw/`: **129** clip hành vi trộm cắp đồ trong cửa hàng (`shop_lifter_*.mp4` → `shoplifting`) và **130** clip mua sắm bình thường không trùng lặp (`shop_lifter_n_*.mp4` → `normal`), gom nhóm nguồn theo ID gốc để chống rò rỉ train/val/test.

## 3. UCF-Crime Annotated Subclips (Cắt đúng đoạn hành vi theo mốc thời gian chuẩn)
- Nguồn video: [ertiaM/Anomaly_Detection_in_Surveillance_Videos](https://huggingface.co/datasets/ertiaM/Anomaly_Detection_in_Surveillance_Videos)
- Mốc thời gian chuẩn: [Temporal_Anomaly_Annotation_for_Testing_Videos.txt](https://huggingface.co/datasets/jinmang2/ucf_crime)
- Đóng góp vào `datasets/raw/`: cắt đúng các phân đoạn hành vi từ 21 video `<= 38 MB` đã gán nhãn thời gian (`35` clip `shoplifting`, `15` clip `fighting`, và `14` clip `normal` nằm cách vùng sự kiện >= 150 khung hình), tất cả dùng chung `source_group_id` theo video gốc.

## Kết quả kiểm tra Manifest (`configs/multiclass_3cls_cpu.yaml`)

| Kiểm tra | Kết quả |
|---|---:|
| Tổng video hợp lệ | 629 / 629 |
| Lớp `normal` (train / val / test) | 210 / 45 / 45 (tổng 300) |
| Lớp `fighting` (train / val / test) | 115 / 25 / 25 (tổng 165) |
| Lớp `shoplifting` (train / val / test) | 114 / 25 / 25 (tổng 164) |
| Video lỗi / trùng SHA-256 | 0 / 0 |
| Nhóm chưa gán nguồn (`fallback_ungrouped`) | 0 |
| Leakage audit | Pass |
