# Dự đoán bệnh tim - Machine Learning + Streamlit

Dự án mẫu cho đồ án: phân tích dữ liệu bệnh tim, trực quan hóa, so sánh thuật toán phân lớp, đánh giá mô hình, lưu pipeline đã huấn luyện và chạy ứng dụng minh họa.

> **Cảnh báo:** Chỉ phục vụ học tập/nghiên cứu. Không phải thiết bị hay công cụ chẩn đoán y khoa, không dùng để tự chẩn đoán hoặc quyết định điều trị.

## 1. Dữ liệu

Dự án gộp bốn tệp processed thuộc **UCI Heart Disease dataset**: Cleveland, Hungary, Switzerland và VA Long Beach (tổng cộng 920 dòng). Mỗi tệp có 13 thuộc tính đầu vào và nhãn gốc `num` có các mức 0-4. Theo thiết lập phổ biến, chuyển nhãn về nhị phân:

- `0`: `num == 0` - không ghi nhận bệnh theo nhãn dữ liệu.
- `1`: `num > 0` - có ghi nhận bệnh theo nhãn dữ liệu (gộp các mức gốc 1-4).

Hai trường có giá trị thiếu: `ca` có 4 giá trị, `thal` có 2 giá trị. Các giá trị `?` được đọc thành missing và xử lý bên trong pipeline để tránh xóa mẫu: median cho biến liên tục; giá trị xuất hiện nhiều nhất cho biến phân loại.

Nguồn chính thức: https://archive.ics.uci.edu/dataset/45/heart+disease

## 2. Thuật toán được so sánh

`src/heart_disease_classification/train_model.py` so sánh 9 ứng viên bằng cùng một quy trình tiền xử lý, nested cross-validation và GridSearchCV:

1. **Logistic Regression** - mô hình tuyến tính cho phân lớp; dễ giải thích hơn nhiều mô hình phi tuyến.
2. **Decision Tree** - tạo các luật phân nhánh; dễ minh họa nhưng có thể overfit.
3. **Random Forest** - tập hợp nhiều cây quyết định với cơ chế bagging.
4. **Extra Trees** - tập hợp cây ngẫu nhiên, dùng làm mô hình đối chứng với Random Forest.
5. **SVM (RBF)** - tìm ranh giới phân lớp dựa trên support vectors và kernel.
6. **K-Nearest Neighbors** - dự đoán dựa trên nhãn của các điểm gần nhất; cần chuẩn hóa thang đo.
7. **Gaussian Naive Bayes** - mô hình xác suất đơn giản dựa trên giả định độc lập có điều kiện.
8. **Gradient Boosting** - xây dựng tuần tự nhiều cây yếu để cải thiện dự đoán.
9. **Voting (LR+SVM+ET)** - soft voting lấy trung bình xác suất ba mô hình cổ điển.

Tài liệu thuật toán: scikit-learn User Guide (các liên kết trong `reports/report.md`).

## 3. Quy trình thực nghiệm

- Giữ nguyên 303 dòng; không xóa các mẫu bị thiếu.
- Tách train/test theo tỷ lệ 80/20, `stratify=y`, `random_state=42`.
- Biến số được median impute và chuẩn hóa; `ca` one-hot, `oldpeak` không log. Ablation 5x5 cho F1 0,801 ± 0,046 với `ca` one-hot/no-log và 0,803 ± 0,045 với `ca` số/no-log, nên chọn cách đơn giản hơn do chênh lệch nằm trong độ lệch chuẩn.
- Tối ưu từng ứng viên trong inner 5-fold GridSearchCV và đánh giá bằng outer RepeatedStratifiedKFold (5 folds × 3 repeats).
- Dùng quy tắc một sai số chuẩn: trong các mô hình nằm trong 1 SE xấp xỉ của F1 CV cao nhất, chọn mô hình đơn giản nhất; test set không dùng để chọn.
- Báo cáo Accuracy, Precision, Recall, F1, ROC-AUC, confusion matrix và ROC curve trên test.
- Sau khi đánh giá holdout, fit lại pipeline đã chọn trên toàn bộ 303 mẫu để tạo artifact dùng trong app. Vì vậy, metric trong báo cáo là từ mô hình được đánh giá trên holdout trước khi fit lại, không phải metric đo trên chính tập đã dùng để fit artifact triển khai.

## 4. Kết quả của lần chạy đã đóng gói

Mô hình được chọn: **Logistic Regression** (`C=1`) theo quy tắc một sai số chuẩn. Extra Trees có F1 trung bình cao nhất (0,801 ± 0,063); Logistic Regression (0,795 ± 0,060), Random Forest (0,796 ± 0,057) và KNN (0,787 ± 0,070) nằm trong 1 SE = 0,0162, nên các mô hình mạnh gần tương đương.

| Chỉ số | Nested CV trung bình trên train | Holdout test |
|---|---:|---:|
| Accuracy | 0,815 ± 0,054 | 0,836 |
| Precision | 0,815 ± 0,082 | 0,737 |
| Recall | 0,783 ± 0,084 | 1,000 |
| F1 | 0,795 ± 0,060 | 0,848 |
| ROC-AUC | 0,886 ± 0,047 | 0,968 |

Ngưỡng phân lớp 0,2851 được chọn từ xác suất OOF trên train để đạt recall mục tiêu 0,90. Brier test là 0,0831 trước và 0,0847 sau hiệu chuẩn, không cải thiện trong lần chia này. Confusion matrix holdout `[[TN, FP], [FN, TP]]`: `[[23, 10], [0, 28]]`.

Tập test chỉ có 61 mẫu, do đó các chỉ số là ước lượng không ổn định và có thể thay đổi với cách chia khác. Không xem ROC-AUC cao là bằng chứng mô hình đã hiệu chuẩn tốt hoặc đủ năng lực lâm sàng.

## 5. Cài đặt và chạy trên Windows

Mở Terminal/PowerShell tại thư mục gốc của dự án.

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Chạy lại pipeline huấn luyện, sinh mô hình và biểu đồ:

```powershell
python -m src.heart_disease_classification.train_model
```

Khởi động ứng dụng web:

```powershell
streamlit run src/heart_disease_classification/app.py
```

Nếu PowerShell chặn kích hoạt môi trường ảo, có thể chạy trực tiếp executable trong `.venv\Scripts\python.exe` và `.venv\Scripts\streamlit.exe`.

## 6. Cấu trúc thư mục

```text
heart-disease-classification/
├── data/
│   └── raw/processed.cleveland.data   # dữ liệu Cleveland gốc
├── models/heart_disease_pipeline.joblib
├── notebooks/heart_disease_classification.ipynb
├── reports/
│   ├── figures/                       # biểu đồ
│   ├── results/                       # CSV/JSON kết quả
│   ├── report.md
│   └── report.docx
├── src/
│   └── heart_disease_classification/
│       ├── app.py                       # ứng dụng Streamlit
│       └── train_model.py                # tiền xử lý, CV, đánh giá, lưu mô hình
├── requirements.txt
└── README.md
```

## 7. Giới hạn cần nêu trong báo cáo

- Dữ liệu Cleveland nhỏ (303 mẫu), cũ, có nguồn gốc từ một nhóm bệnh nhân cụ thể; không đại diện cho mọi quốc gia/nhóm dân số hiện tại.
- Mô hình chỉ phân lớp nhị phân, làm mất thông tin mức độ `num = 1..4` của nhãn gốc.
- Không có external validation, kiểm định tiến cứu, đánh giá hiệu chuẩn xác suất, phân tích sai lệch giữa các nhóm hay phê duyệt lâm sàng.
- Một số thuộc tính là mã phân loại; không diễn giải tương quan số học giữa mã phân loại như mối quan hệ tuyến tính thật.
- Kết quả app không thay thế hỏi bệnh, thăm khám, xét nghiệm hay ý kiến của bác sĩ.


## Bản cập nhật: phân tích đa cohort và nested CV

- Tab **Khám phá dữ liệu** hiển thị audit bốn tập processed Cleveland, Hungary, Switzerland và VA Long Beach.
- Trường quốc tịch đã bị bỏ khỏi form vì không có dữ liệu phù hợp để huấn luyện hoặc kiểm định.
- Xem `reports/report.md` mục 10–11 và `reports/results/multi_cohort_dataset_audit.csv` để biết quy mô, tỷ lệ nhãn và mức thiếu dữ liệu từng tập.
- Mô hình được huấn luyện trên cả bốn cohort; đánh giá holdout ngẫu nhiên gộp chưa thay thế cho kiểm định tách riêng theo cohort hoặc kiểm định lâm sàng.
