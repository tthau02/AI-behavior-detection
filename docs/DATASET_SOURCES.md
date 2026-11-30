# Nguồn Dataset Huấn luyện

## Surveillance Camera Fight Dataset

- Nguồn: [seymanurakti/fight-detection-surv-dataset](https://github.com/seymanurakti/fight-detection-surv-dataset)
- Phiên bản Git đã tải: `ff83b7c521e5ca4eb67a212cc42dbc54f39d6290`
- Bài báo được tác giả yêu cầu trích dẫn: Ş. Aktı, G.A. Tataroğlu, H.K. Ekenel, “Vision-based Fight Detection From Surveillance Cameras,” IPTA 2019.
- Mô tả của repo: 300 video dài khoảng 2 giây, gồm 150 fight và 150 non-fight.
- Giấy phép trong repo là MIT cho phần “Software and associated documentation files”. Giấy phép không nói rõ phạm vi áp dụng lên từng video; video được cắt từ nội dung YouTube. Hãy xác minh quyền sử dụng riêng của media trước khi phân phối, xuất bản hoặc sử dụng thương mại.
- Dữ liệu được tải để sử dụng cục bộ trong workspace này. Không commit hoặc push video lên GitHub.

## Bản sao cục bộ và kiểm tra

Các video được sao chép, không chỉnh sửa, vào `datasets/raw/fighting/` và `datasets/raw/normal/`. Thư mục nguồn tải nằm trong `datasets/downloads/surveillance-fight-source/` và được `.gitignore` loại trừ.

`datasets/raw/metadata.csv` ánh xạ từng đường dẫn clip tới `source_group_id` dựa trên các URL/nhóm nguồn ghi trong `videos.txt`. Nhờ vậy, các clip lấy từ cùng video nguồn luôn nằm cùng một split.

Kết quả chạy `scripts/prepare_dataset.py --config configs/rtx3070.yaml`:

| Kiểm tra | Kết quả |
|---|---:|
| Video hợp lệ | 300 / 300 |
| Fighting / normal | 150 / 150 |
| Video lỗi / trùng SHA-256 | 0 / 0 |
| Số nhóm nguồn (normal / fighting) | 41 / 43 |
| Train (normal / fighting) | 103 / 104 |
| Validation (normal / fighting) | 24 / 23 |
| Test (normal / fighting) | 23 / 23 |
| Leakage audit | Pass |

Các kết quả trên xác nhận chất lượng đọc và chia tập của pipeline, không xác nhận độ chính xác ngoài thực tế. Bộ dữ liệu nhỏ và được tạo từ nguồn web; cần đánh giá chéo trên dữ liệu giám sát thực tế phù hợp với môi trường triển khai.
