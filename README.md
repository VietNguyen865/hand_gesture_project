# Hand Gesture Recognition — Computer Vision giữa kỳ

Nhận dạng năm lớp `thumbs_up`, `thumbs_down`, `stop_palm`, `ok`, `other` từ ảnh MANUS-HaGRID V1 đã crop theo bbox. Notebook 01 dùng baseline raw HSV, notebook 02 dùng raw Lab, notebook 03 dùng raw RGB và raw gray. Mỗi baseline resize ảnh crop bbox về 32×32 rồi trải phẳng pixel. Hai nhánh xử lý ảnh trong mỗi notebook dùng HOG; mọi nhánh đều thử SVM, kNN và Softmax (logistic regression đa lớp).

## Cấu trúc

```text
hand_gesture_project/
├── data/
│   ├── manus_hagrid/               nguồn tải về; không commit
│   └── metadata/
│       └── person1_hagrid_v1_seed42_splits.csv
├── src/
│   ├── config.py                   nhãn và tham số mặc định
│   ├── dataset.py                  tạo/đọc split và crop bbox từ tar
│   ├── preprocessing.py            màu, lọc, resize, gamma
│   ├── segmentation.py             Region Growing, K-means, Lab chroma, Canny, morphology, contour
│   ├── features.py                 HOG và vector raw HSV, Lab, RGB, gray
│   ├── models.py                   SVM, kNN, Softmax và metric
│   ├── augmentation.py             biến đổi hình học tùy chọn
│   ├── data_utils.py               tiện ích dữ liệu video cũ, không dùng giữa kỳ
│   └── __init__.py
├── experiments/
│   ├── 01_person1_hsv_v_gamma.ipynb
│   ├── 02_person2_lab_kmeans.ipynb
│   └── 03_person3_hog_canny.ipynb
├── results/previous_outputs/       bản notebook cũ để xem output, không chạy
├── requirements.txt
└── README.md
```

## Cài đặt và tải dữ liệu

Mở PowerShell tại thư mục gốc repo rồi chạy:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
hf download QFun/MANUS-HaGRID --repo-type dataset --include "data/hagrid_v1/train/*.tar" --include "data/hagrid_v1/test/*.tar" --include "metadata/hagrid_v1_manifest.parquet" --include "HaGRID_V1_train_prompt.jsonl" --local-dir "data/manus_hagrid"
python -m notebook
```

Không giải nén `.tar`. Nguồn: [QFun/MANUS-HaGRID](https://huggingface.co/datasets/QFun/MANUS-HaGRID), subset `hagrid_v1`. Dữ liệu rất lớn; tải một lần cho mỗi máy. Xem giấy phép trên dataset card trước khi chia sẻ.

## Split dùng chung

`src.dataset.load_shared_manifest()` đọc `data/metadata/person1_hagrid_v1_seed42_splits.csv`. Nếu thiếu, nó tạo lại từ manifest và prompt gốc với seed 42. Có 2.000 train, 500 validation, 1.000 official test, mỗi split cân bằng năm lớp. `other` gộp cử chỉ ngoài bốn lệnh. Các thành viên nên commit/chia sẻ file CSV này để bảo đảm đúng cùng sample ID. Crop dùng ảnh `full_rgb.png`, tọa độ bbox và padding 5% trong CSV. Không cần `hand_rgb` hay giải nén shard.

Chạy ba notebook từ project hoặc thư mục `experiments` theo thứ tự bất kỳ. Mỗi notebook hiển thị sáu ảnh ở các bước quan trọng, chọn tham số bằng validation rồi đánh giá official test một lần. Output cũ trong `results/previous_outputs` là kết quả của code trước khi sửa; **hãy Run All notebook hiện tại trước khi trích số liệu báo cáo**.

## Các bước của ba người

1. Người 1: gamma tắt + Region Growing + HOG; adaptive gamma + Region Growing + HOG; raw HSV pixels.
2. Người 2: Lab + K-means + HOG; Lab + K-means + lọc chroma + HOG; raw Lab pixels.
3. Người 3: HOG grayscale; Canny + HOG mask; raw RGB pixels; raw gray pixels. Mỗi phương pháp chạy cả ba model.

Macro-F1 và confusion matrix dùng để so sánh. Không dùng test chọn ngưỡng, K, gamma hay model. Không báo IoU/Dice vì không có ground-truth mask. Phân loại crop bbox chưa phải phát hiện bàn tay trong ảnh toàn cảnh. Phần webcam/slide là phạm vi phát triển sau.

Cuối notebook 01 và 02 có bảng ba phương pháp × ba mô hình; notebook 03 có bảng bốn phương pháp × ba mô hình. Bảng gồm test accuracy và test macro-F1. Baseline pixel chỉ resize ảnh crop bbox, chuyển hệ màu tương ứng rồi trải phẳng; nó không dùng gamma, segmentation, Canny hay HOG. Các baseline giúp so sánh pipeline xử lý ảnh với việc dùng trực tiếp giá trị pixel.

## Cách đọc các thí nghiệm mới

Khởi động kernel mới rồi chạy `Restart & Run All` cho từng notebook. Notebook 01 thử lọc ảnh; adaptive gamma với `target` và `gamma_max` (gồm nhánh tắt gamma); Region Growing với tolerance và connectivity; morphology, diện tích component; HOG; rồi SVM/kNN/Softmax. Notebook 02 thử resize, bộ lọc, tỷ lệ vùng lấy màu Lab tham chiếu, số cụm K, morphology, diện tích component và HOG; sau đó tune ngưỡng chroma `C = sqrt((a−128)² + (b−128)²)` và chạy ba model cho cả hai nhánh. Notebook 03 tune riêng HOG grayscale và nhánh Canny (resize, hai ngưỡng, Gaussian, closing, diện tích component/contour, HOG), rồi tune ba model cho mỗi nhánh.

Mỗi sweep nhanh dùng tập con cân bằng của train/validation; các tổ hợp dẫn đầu quan trọng được kiểm tra lại trên toàn bộ 2.000 train/500 validation. `macro_f1` trong bảng là căn cứ chọn tham số; hình sáu ảnh giúp phát hiện mask sai. "Tốt nhất" chỉ có nghĩa là tốt nhất trong các giá trị đã thử. Không dùng 1.000 ảnh test để điều chỉnh cấu hình. Các phép thử Lab + K-means và nhiều cấu hình HOG có thể chạy lâu; output cũ trong `results/previous_outputs` không đại diện cho code mới.

Notebook 01 giữ các sweep và hình gamma để khảo sát, nhưng phần train/validation/test cuối đã khóa về cấu hình cũ: resize 224, Median 3×3, Region Growing tolerance 36/connectivity 4, opening 3, min_area 10, HOG 96/cell 8/9 bins. Nhánh adaptive dùng `target=0.45`, `gamma_max=1.6`; nhánh off dùng cùng tham số còn lại. Sweep `gamma_max=1.0/1.6/2.2` và biểu đồ 50 ảnh validation là phần khảo sát, không thay cấu hình cuối. Bảng validation và bảng test ghép cặp dùng cùng SVM C=10; hai nhánh cũng được tune model riêng để so sánh hệ thống hoàn chỉnh. Notebook 02 giữ cả `K-means color` và `K-means + chroma` đến bảng test cuối; có thử `attempts=1/3/5` của K-means. Mỗi nhánh chạy SVM, kNN và Softmax trên cùng ảnh/split. Nếu lọc chroma làm mất tay hoặc điểm giảm, ghi nhận đó là kết quả thực nghiệm; không chọn nhánh theo điểm test.
