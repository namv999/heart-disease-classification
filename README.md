# Dự đoán bệnh tim - Machine Learning + Streamlit

Dự án học máy minh họa: phân tích dữ liệu bệnh tim, so sánh bộ phân lớp, đánh giá pipeline và chạy ứng dụng Streamlit.

> **Cảnh báo:** Chỉ phục vụ học tập/nghiên cứu. Đây không phải thiết bị hoặc công cụ chẩn đoán y khoa, không dùng để tự chẩn đoán hay quyết định điều trị.

## 1. Dữ liệu

Mô hình dùng bốn tệp processed của UCI Heart Disease: Cleveland, Hungary, Switzerland và VA Long Beach, tổng cộng 920 mẫu với 13 thuộc tính đầu vào. Nhãn gốc num được đổi thành nhị phân:

- 0: num = 0, không ghi nhận bệnh theo nhãn dữ liệu.
- 1: num > 0, có ghi nhận bệnh theo nhãn dữ liệu, gộp các mức gốc 1–4.

Tệp dùng dấu hỏi cho các giá trị thiếu. Ngoài ra, pipeline coi chol = 0 và trestbps = 0 là thiếu vì đây không phải phép đo sinh lý hợp lệ: dữ liệu có 172 số 0 ở chol (123 Switzerland, 49 VA) và 1 số 0 ở trestbps (VA). Sau quy tắc này, summary ghi 202 giá trị thiếu ở chol và 60 ở trestbps. Các giá trị thiếu được impute bên trong pipeline.

Nguồn: [UCI Machine Learning Repository - Heart Disease](https://archive.ics.uci.edu/dataset/45/heart+disease).

## 2. Mô hình và tiền xử lý

Tệp src/heart_disease_classification/train_model.py so sánh 9 ứng viên: Logistic Regression, Decision Tree, Random Forest, Extra Trees, SVM RBF, K-Nearest Neighbors, Gaussian Naive Bayes, Gradient Boosting và soft Voting (LR+SVM+ET).

Biến số được impute bằng median và chuẩn hóa; biến phân loại được impute bằng mode rồi One-Hot Encoding. ca được dùng như biến số. oldpeak giữ nguyên thang đo, median-impute và chuẩn hóa; không bật log-transform vì dữ liệu có giá trị âm.

## 3. Thiết kế thực nghiệm

- Chia train/test 80/20 (736/184 mẫu), random_state=42; stratify đồng thời theo cohort và nhãn.
- Dùng nested cross-validation: outer RepeatedStratifiedKFold 5 folds × 3 repeats; inner GridSearchCV 5 folds, tối ưu F1.
- Tính ngưỡng phân lớp từ xác suất out-of-fold trên train để đạt recall mục tiêu 0,90.
- Sau khi xem kết quả CV, tiêu chí ban đầu dựa trên độ đơn giản được đổi thành quy tắc hậu nghiệm: trong nhóm mô hình có F1 CV không thấp hơn mô hình đứng đầu quá 1 SE (std/√5), so sánh SVM với Voting bằng AUC LOCO trung bình ở Cleveland, Hungary và VA. Switzerland không dùng để xếp hạng vì chỉ có 8 mẫu âm. Nếu không có SVM/Voting trong nhóm đủ điều kiện, dùng ROC-AUC CV cao nhất.
- KNN và Gradient Boosting cũng nằm trong nhóm 1 SE nhưng không được đưa vào so sánh LOCO cặp SVM/Voting; vì vậy lựa chọn này không chứng minh Voting đứng đầu toàn bộ nhóm.
- Chỉ số recall/precision/F1 trong cross-validation dùng predict() mặc định với ngưỡng 0,5. Holdout và LOCO dùng ngưỡng đã chọn từ OOF, nên recall của chúng không so sánh trực tiếp với recall CV.
- Tạo leave-one-cohort-out để xem mô hình thay đổi ra sao khi giữ lại từng cohort. Siêu tham số đã được chọn trên train có mẫu từ mọi cohort, nên kết quả LOCO có thể lạc quan.

## 4. Kết quả lần chạy hiện tại

Mô hình được chọn là **Voting (LR+SVM+ET)**. KNN có F1 CV cao nhất (0,829 ± 0,025), nhưng KNN, Voting, SVM và Gradient Boosting đều nằm trong vùng 1 SE. So sánh hai ứng viên SVM/Voting bằng LOCO trên Cleveland, Hungary và VA cho AUC trung bình 0,795 với SVM và 0,829 với Voting; theo quy tắc này chọn Voting.

| Chỉ số | Nested CV của Voting | Holdout |
|---|---:|---:|
| Accuracy | 0,807 ± 0,035 | 0,826 |
| Precision | 0,821 ± 0,042 | 0,802 |
| Recall | 0,835 ± 0,063 | 0,912 |
| F1 | 0,826 ± 0,034 | 0,853 |
| ROC-AUC | 0,887 ± 0,027 | 0,885 |

Ngưỡng áp dụng trên holdout là **0,3912**. Confusion matrix theo thứ tự [[TN, FP], [FN, TP]] là [[59, 23], [9, 93]]. Brier score của điểm thô là 0,1328; mức nền dự đoán hằng theo tỷ lệ dương holdout có Brier xấp xỉ 0,247. Calibration không được chạy lại, và Brier thấp hơn mức nền trên tập này không chứng minh điểm đã được hiệu chuẩn.

LOCO với cùng ngưỡng:

| Cohort giữ lại | Mẫu | Mẫu âm | Recall | Specificity | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Cleveland | 303 | 164 | 0,935 | 0,451 | 0,864 |
| Hungary | 294 | 188 | 0,915 | 0,707 | 0,889 |
| Switzerland | 123 | 8 | 0,826 | 0,500 | 0,771 |
| VA Long Beach | 200 | 51 | 0,893 | 0,373 | 0,733 |

Trên Cleveland và Hungary, AUC của Voting là 0,864 và 0,889; VA yếu hơn ở 0,733. Specificity tại cùng ngưỡng là 0,451, 0,707 và 0,373, trong khi holdout gộp đạt 0,720. Đây cho thấy khả năng xếp hạng và hiệu quả của một ngưỡng cố định là hai vấn đề khác nhau. Ngưỡng 0,391 được chọn trên dữ liệu train gộp có 55,3% mẫu dương; thay đổi tỷ lệ nền hoặc phân phối điểm giữa cohort có thể làm ngưỡng kém phù hợp. Đây là diễn giải phù hợp với cohort/score shift, chưa phải kết luận đã xác định nguyên nhân.

LOCO là phép sàng lọc, chưa phải ước lượng tổng quát hóa sạch: siêu tham số được tune trên train có mẫu của cả bốn cohort, AUC LOCO được dùng để chọn giữa hai ứng viên, và chỉ SVM/Voting được so sánh dù KNN/Gradient Boosting cũng đủ điều kiện. Vì vậy AUC LOCO của Voting không độc lập và không chứng minh Voting chắc chắn tốt hơn SVM. Switzerland chỉ có 8 mẫu âm nên specificity và ROC-AUC của nhóm này không ổn định. Holdout gộp cũng không thay thế external validation.

### Ablation thuộc tính thiếu nhiều

Giữ nguyên siêu tham số và ngưỡng của Voting, rồi tính trung bình AUC LOCO trên Cleveland, Hungary và VA:

| Thuộc tính bỏ khỏi pipeline | Trung bình AUC |
|---|---:|
| Không bỏ | 0,829 |
| ca và thal | 0,830 |
| ca, thal và slope | 0,829 |

Chênh lệch tối đa 0,001, thấp hơn mức 0,02 được dùng để xem là hòa. Bỏ ca/thal giữ AUC gần như nguyên vẹn nhưng làm specificity tại ngưỡng hiện tại thay đổi theo cohort, giảm ở VA từ 0,373 xuống 0,275. Siêu tham số không được tune lại, và LOCO chỉ có ba cohort trong phép tính trung bình; đây là kiểm tra độ nhạy tương đối, không phải chứng minh các thuộc tính không có tín hiệu. Pipeline chính vẫn giữ nguyên; nếu bỏ thuộc tính thì cần đánh giá lại ngưỡng và holdout.

Các kết quả đầy đủ nằm trong reports/results/summary.json, model_comparison.csv, holdout_predictions.csv, loco_model_comparison.csv, leave_one_cohort_out.csv và loco_missingness_ablation.csv.

## 5. Chạy dự án trên Windows

Mở PowerShell tại thư mục dự án:

    .\.venv\Scripts\python.exe -m src.heart_disease_classification.train_model
    .\.venv\Scripts\streamlit.exe run src/heart_disease_classification/app.py

App đọc decision_threshold từ reports/results/summary.json và áp dụng ngưỡng đó lên predict_proba. Nếu thiếu metadata, app dùng mặc định 0,5. App hiển thị đầu ra dạng điểm sàng lọc 0–1, không phải phần trăm xác suất bệnh đã hiệu chuẩn; Voting dùng class_weight cân bằng lớp và chưa có đánh giá calibration mới.

## 6. Cấu trúc

    data/raw/                         Bốn tệp processed UCI
    models/heart_disease_pipeline.joblib
    reports/figures/                  Biểu đồ được sinh khi train
    reports/results/                  Summary, CSV kết quả và audit
    reports/report.md                 Báo cáo chi tiết
    reports/report.docx               Bản Word đồng bộ với báo cáo chi tiết
    src/heart_disease_classification/
      app.py
      train_model.py
    README.md

## 7. Giới hạn

- Các cohort có tỷ lệ nhãn và mức thiếu dữ liệu khác nhau; kết quả gộp có thể che khuất sai khác giữa nơi thu thập.
- LOCO hiện dùng siêu tham số chọn từ train có chứa mẫu của cohort được giữ lại; cần thiết kế nested group validation nếu muốn ước lượng nghiêm ngặt hơn.
- Switzerland chỉ có 8 mẫu âm; không diễn giải specificity/AUC của nhóm này như ước lượng ổn định.
- Bộ dữ liệu cũ, không đại diện cho mọi nhóm dân số hiện tại; chưa có external validation, kiểm định tiến cứu, hay thẩm định lâm sàng.
- Điểm mô hình không phải xác suất lâm sàng. Không dùng app cho quyết định y tế.
