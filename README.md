# Hand Gesture Recognition for Slide Control

Dự án giữa kỳ môn Computer Vision: phân loại năm cử chỉ tay từ ảnh MANUS-HaGRID V1 đã crop theo bounding box. Nhóm khảo sát các pipeline xử lý ảnh cổ điển, HOG và baseline raw pixel; mỗi pipeline được đánh giá bằng SVM, kNN và Softmax.

## Bài toán và phạm vi

Năm nhãn trong dự án:

| Nhãn | Ý nghĩa / hành động dự kiến |
|---|---|
| `thumbs_up` | Chuyển slide tiếp |
| `thumbs_down` | Quay lại slide trước |
| `stop_palm` | Dừng trình chiếu |
| `ok` | Tiếp tục trình chiếu |
| `other` | Không phát lệnh |

Giữa kỳ tập trung phân loại ảnh tay đã crop bằng bbox có sẵn. Nhóm chưa phát hiện tay từ ảnh toàn cảnh, xử lý webcam liên tục hoặc điều khiển ứng dụng trình chiếu thực tế.

## Cấu trúc dự án

```text
hand_gesture_project/
├── data/
│   ├── manus_hagrid/                 # dữ liệu tải cục bộ, không commit
│   └── metadata/
│       └── person1_hagrid_v1_seed42_splits.csv
├── src/
│   ├── config.py                     # nhãn và cấu hình chung
│   ├── dataset.py                    # đọc manifest, shard và crop bbox
│   ├── preprocessing.py              # đổi màu, resize, lọc, adaptive gamma
│   ├── segmentation.py               # Region Growing, K-means, Canny, mask
│   ├── features.py                   # HOG và raw pixel features
│   ├── models.py                     # SVM, kNN, Softmax
│   ├── augmentation.py               # phép biến đổi ảnh
│   ├── data_utils.py                 # tiện ích dữ liệu video dùng cho mở rộng
│   └── __init__.py
├── experiments/
│   ├── 01_person1_hsv_v_gamma.ipynb
│   ├── 02_person2_lab_kmeans.ipynb
│   └── 03_person3_hog_canny.ipynb
├── requirements.txt
├── .gitignore
└── README.md
```

## Dữ liệu và cách chia

Nguồn: [QFun/MANUS-HaGRID](https://huggingface.co/datasets/QFun/MANUS-HaGRID), subset HaGRID V1. Notebook lấy ảnh `full_rgb.png` và bbox từ metadata để crop tay; các hướng dùng chung danh sách mẫu.

| Split thực nghiệm | Số ảnh | Mỗi lớp |
|---|---:|---:|
| Train | 2.000 | 400 |
| Validation | 500 | 100 |
| Test | 1.000 | 200 |
| **Tổng** | **3.500** | **700** |

`data/metadata/person1_hagrid_v1_seed42_splits.csv` lưu sample ID, nhãn, split và tọa độ crop để cả nhóm dùng cùng dữ liệu. File CSV được đưa lên GitHub; các shard lớn không được commit. `other` gộp các cử chỉ ngoài bốn lớp mục tiêu.

## Cài đặt và tải dữ liệu

Mở PowerShell tại thư mục gốc repo:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Nếu chưa có lệnh `hf`, cài Hugging Face CLI:

```powershell
python -m pip install -U huggingface_hub
```

Tải shard và metadata cần thiết vào thư mục bị Git bỏ qua:

```powershell
hf download QFun/MANUS-HaGRID --repo-type dataset `
  --include "data/hagrid_v1/train/*.tar" `
  --include "data/hagrid_v1/test/*.tar" `
  --include "metadata/hagrid_v1_manifest.parquet" `
  --include "HaGRID_V1_train_prompt.jsonl" `
  --local-dir "data/manus_hagrid"
```

Không cần giải nén `.tar`. Sau khi tải, kiểm tra thư mục `data/manus_hagrid` có shard train/test và metadata. Đọc điều khoản sử dụng trên dataset card trước khi chia sẻ dữ liệu.

## Chạy notebook

```powershell
python -m notebook
```

Mở notebook từ thư mục repo và chọn **Restart Kernel → Run All**. Lần chạy đầu có thể lâu do đọc shard, crop ảnh và khảo sát tham số. Nếu vừa thay đổi mã trong `src`, restart kernel để Python nạp module mới. Lưu notebook sau khi chạy để output phản ánh mã hiện tại.

## Ba hướng thực nghiệm

| Notebook | Pipeline xử lý ảnh | Baseline raw pixel |
|---|---|---|
| 01 – Người 1 | HSV/V → gamma bật/tắt → Region Growing → morphology → HOG trên mask | Raw HSV |
| 02 – Người 2 | Lab → K-means → morphology; so sánh mask cơ bản và lọc chroma → HOG trên mask | Raw Lab |
| 03 – Người 3 | HOG trực tiếp trên ảnh xám; Canny → mask → HOG | Raw RGB và raw gray |

Baseline raw resize crop về 32×32, chuyển sang hệ màu tương ứng, trải phẳng và chuẩn hóa pixel. Baseline không dùng phân đoạn hoặc HOG. Mỗi pipeline thử SVM, kNN và Softmax; tham số chọn trên validation trước khi đánh giá test.

### HOG và hình trực quan

Notebook khảo sát kích thước ảnh, cell và số bin. `8 bin` là cấu hình thử nghiệm bổ sung; cấu hình tham chiếu theo lab là **9 bin, cell 8×8 pixel, block 2×2 cell**. Các cell trực quan vẽ hướng gradient theo cell để minh họa; descriptor huấn luyện vẫn do `cv2.HOGDescriptor` tính.

## Đánh giá và giới hạn

- Dùng macro-F1 trên validation để chọn cấu hình; không dùng test để tune.
- Báo cáo accuracy, macro-F1, confusion matrix, lỗi theo lớp và thời gian xử lý.
- Phân tích riêng trường hợp `other` bị nhận thành cử chỉ điều khiển.
- Không có mask ground truth nên không báo IoU/Dice; nhận xét mask bằng ảnh là đánh giá định tính.
- Thời gian đo trên ảnh đã crop bbox, chưa gồm webcam hoặc phát hiện tay trên ảnh toàn cảnh.
- Foreground ratio hỗ trợ quan sát mask, không thay thế metric phân đoạn có ground truth.

## Trước khi đưa kết quả vào báo cáo

Output đã lưu có thể thuộc lần chạy cũ. Sau khi mã, dữ liệu hoặc tham số thay đổi, restart kernel và chạy lại notebook liên quan; kiểm tra các cell raw pixel, HOG và bảng tổng hợp cuối không lỗi. Chỉ trích số liệu từ lần chạy hiện tại.

Notebook 01 có phép đối chứng gamma on/off với cấu hình cố định để xem riêng ảnh hưởng gamma; bảng tune model riêng so sánh các hệ thống đã chọn tham số riêng. Không quy chênh lệch giữa hai pipeline cho riêng một bước nếu các bước khác cũng thay đổi.

## Hướng phát triển cuối kỳ

Nhóm dự kiến thử CNN/đặc trưng học sâu, rồi xây dựng luồng webcam gồm phát hiện và crop bàn tay, phân loại, ổn định dự đoán qua nhiều frame và ánh xạ nhãn sang thao tác slide. Cần kiểm thử trên video độc lập với nhiều người, điều kiện sáng và phông nền; đánh giá độ chính xác, độ trễ và lệnh kích hoạt nhầm.
