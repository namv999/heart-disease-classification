# Báo cáo đồ án: Phân tích và phân lớp dữ liệu bệnh tim bằng Machine Learning

**Phạm vi:** Bốn cohort processed của UCI Heart Disease: Cleveland, Hungary, Switzerland và VA Long Beach.
**Mục tiêu:** Phân tích dữ liệu, so sánh bộ phân lớp, đánh giá khả năng phân loại, lưu pipeline và xây dựng app minh họa.

> **Giới hạn:** Đây là đồ án học máy trên dữ liệu công khai, lịch sử. Ứng dụng không phải thiết bị y tế, chưa được xác thực lâm sàng và không dùng để tự chẩn đoán hay quyết định điều trị.

## 1. Bài toán và dữ liệu

UCI Heart Disease gồm các tệp processed có cùng 13 thuộc tính đầu vào và nhãn gốc num. Thí nghiệm này gộp bốn cohort: Cleveland (303 mẫu), Hungary (294), Switzerland (123) và VA Long Beach (200), tổng cộng **920 mẫu**. Nhãn được đổi thành nhị phân: num = 0 thành lớp 0; num > 0 thành lớp 1, gộp các mức 1–4.

| Cohort | Số mẫu | num > 0 | num = 0 | Tỷ lệ num > 0 | Ô dấu hỏi trong tệp gốc |
|---|---:|---:|---:|---:|---:|
| Cleveland | 303 | 139 | 164 | 45,87% | 6 |
| Hungary | 294 | 106 | 188 | 36,05% | 782 |
| Switzerland | 123 | 115 | 8 | 93,50% | 273 |
| VA Long Beach | 200 | 149 | 51 | 74,50% | 698 |
| **Tổng** | **920** | **509** | **411** | **55,33%** | **1.759** |

Tỷ lệ nhãn là tỷ lệ trong các tệp nghiên cứu, không phải tỷ lệ hiện mắc đại diện cho dân số. Các nhóm khác nhau đáng kể về phân bố nhãn và mức thiếu dữ liệu.

### 1.1. Giá trị 0 được coi là thiếu

Sau khi chuyển các cột đầu vào về kiểu số, pipeline coi chol = 0 và trestbps = 0 là missing. Có **172** số 0 ở chol: 123 tại Switzerland và 49 tại VA Long Beach; có **1** số 0 ở trestbps tại VA Long Beach. Đây là các mã thiếu dạng số 0 trong các tệp đó, không phải các phép đo được dùng như giá trị thật.

Số missing thực tế mà pipeline chuyển cho imputer:

| Thuộc tính | Số missing |
|---|---:|
| trestbps | 60 |
| chol | 202 |
| fbs | 90 |
| restecg | 2 |
| thalach | 55 |
| exang | 55 |
| oldpeak | 62 |
| slope | 309 |
| ca | 611 |
| thal | 486 |

Audit gốc trong multi_cohort_dataset_audit.csv đếm các dấu hỏi trước quy tắc recode số 0. Giá trị missing sau xử lý được ghi trong summary.json.

## 2. Các thuật toán

Pipeline so sánh 9 ứng viên bằng cùng một cách chia và tiền xử lý:

1. Logistic Regression
2. Decision Tree
3. Random Forest
4. Extra Trees
5. SVM với RBF kernel
6. K-Nearest Neighbors
7. Gaussian Naive Bayes
8. Gradient Boosting
9. Soft Voting gồm Logistic Regression, SVM và Extra Trees

Các mô hình tuyến tính và phi tuyến được đưa vào để so sánh thực nghiệm; không có thuật toán nào mặc định là tốt nhất cho mọi dữ liệu. Tham khảo hướng dẫn scikit-learn trong phần Tài liệu.

## 3. Tiền xử lý và thiết kế thực nghiệm

- Đọc dấu hỏi thành missing, chuyển các trường dữ liệu sang dạng số và tạo nhãn nhị phân.
- Median imputation và StandardScaler được dùng cho biến số. Các giá trị 0 của chol và trestbps được đổi thành missing trước khi fit pipeline.
- Biến phân loại được impute bằng mode và One-Hot Encoding. ca được dùng như biến số; oldpeak được median-impute và chuẩn hóa nhưng không log-transform.
- oldpeak có giá trị âm trong dữ liệu gộp, thấp nhất là -2,6. Vì vậy không bật log1p, vốn không phù hợp với một số giá trị nhỏ hơn -1.
- Mọi bước imputation và scale được đặt trong Pipeline/ColumnTransformer để chỉ fit trên phần train của từng fold.
- Tách train/test theo tỷ lệ 80/20, random_state=42; stratify theo tổ hợp cohort và nhãn. Tập train có 736 mẫu, holdout có 184 mẫu.
- Tối ưu từng ứng viên bằng GridSearchCV 5-fold bên trong RepeatedStratifiedKFold 5-fold × 3 lần lặp. F1 là mục tiêu tối ưu; Accuracy, Precision, Recall, F1 và ROC-AUC được ghi lại.

Sai số chuẩn cho quy tắc một SE được ước lượng là độ lệch chuẩn F1 chia căn bậc hai của 5, không phải 15, vì các lượt lặp dùng chung dữ liệu và không độc lập hoàn toàn. Đây là quy tắc chọn mô hình thực dụng, không phải kiểm định thống kê.

## 4. Chọn ngưỡng và kết quả

### 4.1. So sánh nested cross-validation

| Thuật toán | F1 CV | ROC-AUC CV |
|---|---:|---:|
| K-Nearest Neighbors | 0,829 ± 0,025 | 0,872 ± 0,028 |
| Voting (LR+SVM+ET) | 0,826 ± 0,034 | **0,887 ± 0,027** |
| SVM (RBF) | 0,823 ± 0,027 | 0,884 ± 0,023 |
| Gradient Boosting | 0,818 ± 0,032 | 0,874 ± 0,031 |
| Random Forest | 0,815 ± 0,030 | 0,882 ± 0,029 |
| Logistic Regression | 0,814 ± 0,036 | 0,880 ± 0,030 |
| Extra Trees | 0,802 ± 0,029 | 0,876 ± 0,027 |
| Gaussian Naive Bayes | 0,793 ± 0,033 | 0,859 ± 0,034 |
| Decision Tree | 0,757 ± 0,039 | 0,809 ± 0,033 |

F1 cao nhất là 0,829236 ± 0,024525; SE ước lượng là **0,010968**, tạo nhóm đủ điều kiện gồm KNN, Voting, SVM và Gradient Boosting. Quy tắc ban đầu chọn mô hình đơn giản nhất đã được thay sau khi xem kết quả CV; lựa chọn trong phiên bản này là **hậu nghiệm**. Phần LOCO tiếp theo chỉ so sánh SVM với Voting, hai mô hình đang được cân nhắc về chất lượng xác suất và độ phức tạp. KNN và Gradient Boosting vẫn đủ điều kiện theo 1 SE nhưng không được đưa vào so sánh đó, nên kết quả không phải lựa chọn toàn cục giữa mọi ứng viên. Switzerland bị bỏ khỏi xếp hạng AUC vì chỉ có 8 mẫu âm.

CV Recall trong bảng dùng estimator.predict(), tức ngưỡng mặc định 0,5. Ngưỡng ra quyết định được chọn riêng từ xác suất out-of-fold trên train: ngưỡng cao nhất đạt recall mục tiêu 0,90 là **0,391239**. Holdout dùng ngưỡng này, vì vậy recall holdout và recall CV không so sánh trực tiếp được.

### 4.2. Holdout

Mô hình Voting đã chọn có best parameters: Logistic Regression C=1 và SVM C=1.

| Chỉ số | CV của mô hình chọn | Holdout |
|---|---:|---:|
| Accuracy | 0,807 | 0,826 |
| Precision | 0,821 | 0,802 |
| Recall | 0,835 | 0,912 |
| F1 | 0,826 | 0,853 |
| ROC-AUC | 0,887 | 0,885 |

Confusion matrix của holdout, thứ tự [[TN, FP], [FN, TP]]:

| | Dự đoán 0 | Dự đoán 1 |
|---|---:|---:|
| Thực tế 0 | 59 | 23 |
| Thực tế 1 | 9 | 93 |

Specificity holdout là 59/82 = **0,720**. Precision 0,802 tương ứng 93/116 dự đoán dương; có 23 false positive trong 82 mẫu âm. Holdout gồm 82 mẫu âm và 102 mẫu dương; các chỉ số có thể dao động đáng kể khi đổi cách chia. Brier score của điểm thô là **0,132815**; dự đoán hằng theo tỷ lệ dương của chính holdout có Brier khoảng 0,247. Giá trị thấp hơn mức nền trên tập này không chứng minh calibration tốt. Calibration không được chạy lại trong lần này, do đó báo cáo không nêu kết luận từ thí nghiệm hiệu chuẩn cũ. Holdout đã đổi do dùng stratify theo cohort và nhãn, nên không so trực tiếp AUC 0,885 với kết quả lần chạy trước. Brier 0,133 cũng không so trực tiếp với lần trước vì mô hình và test set đã đổi.

### 4.3. Leave-one-cohort-out

Hai ứng viên được đánh giá trên cùng các cohort. Mỗi model dùng ngưỡng riêng chọn từ xác suất OOF: 0,408271 cho SVM và 0,391239 cho Voting.

| Ứng viên | Cleveland AUC | Hungary AUC | Switzerland AUC* | VA AUC | Trung bình Cleveland/Hungary/VA |
|---|---:|---:|---:|---:|---:|
| SVM (RBF) | 0,794 | 0,859 | 0,796 | 0,731 | 0,795 |
| Voting (LR+SVM+ET) | 0,864 | 0,889 | 0,771 | 0,733 | 0,829 |

*Switzerland có 8 mẫu âm nên AUC có bất định cao; không dùng để chọn giữa hai ứng viên.

Bảng dưới đây ghi Recall và Specificity ở ngưỡng của model được chọn, 0,391239.

| Cohort giữ lại | n | Mẫu âm | Recall | Specificity | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Cleveland | 303 | 164 | 0,935 | 0,451 | 0,864 |
| Hungary | 294 | 188 | 0,915 | 0,707 | 0,889 |
| Switzerland | 123 | 8 | 0,826 | 0,500 | 0,771 |
| VA Long Beach | 200 | 51 | 0,893 | 0,373 | 0,733 |

AUC ở Cleveland và Hungary lần lượt là 0,864 và 0,889; VA thấp hơn ở 0,733. Trong khi đó, specificity tại cùng ngưỡng là 0,451, 0,707 và 0,373, thấp hơn nhiều so với 0,720 trên holdout gộp. Specificity 0,451 nghĩa là hơn một nửa mẫu âm Cleveland bị dự đoán dương ở ngưỡng này. VA cũng có 748 ô đầu vào thiếu theo quy tắc pipeline (28,8%), trong đó 49 giá trị chol = 0 được chuyển thành missing; sự trùng hợp này chưa xác định missingness là nguyên nhân của AUC thấp hơn. Kết quả cho thấy khả năng xếp hạng mẫu dương cao hơn mẫu âm và khả năng chuyển giao một ngưỡng quyết định là hai thuộc tính khác nhau. Ngưỡng 0,391 được chọn từ train gộp có 55,3% mẫu dương; thay đổi tỷ lệ nền hoặc phân phối điểm theo cohort có thể làm ngưỡng không phù hợp. Dữ liệu hiện tại gợi ý cohort/score shift, nhưng chưa xác định nguyên nhân hay chứng minh lỗi chỉ nằm ở calibration.

LOCO hiện có giới hạn quan trọng: estimator đưa vào LOCO đã được tune trên X_train, mà X_train có chứa một phần mẫu từ cohort đang giữ lại. Vì thế siêu tham số đã gián tiếp nhìn thấy dữ liệu của từng cohort; LOCO có thể lạc quan. AUC LOCO cũng được dùng để chọn giữa SVM và Voting, nên điểm của model được chọn không còn là đánh giá độc lập. Chênh lệch trung bình 0,829 so với 0,795 chỉ dựa trên ba cohort; điểm của Voting cao hơn ở Cleveland/Hungary nhưng gần như ngang SVM ở VA. Kết quả là hướng chọn cho đồ án, không phải bằng chứng Voting chắc chắn hơn SVM. KNN và Gradient Boosting cũng đủ điều kiện theo 1 SE F1 nhưng không được so LOCO trong bước hậu nghiệm này. Switzerland chỉ có 8 mẫu âm nên specificity và AUC của nhóm này rất không ổn định. Muốn có đánh giá nghiêm ngặt hơn cần lồng việc chọn siêu tham số và mô hình trong từng lần chia theo nhóm.

### 4.4. Ablation ca, thal và slope

Giữ nguyên siêu tham số Voting từ lần tune và cùng ngưỡng 0,391239, thay tiền xử lý để lần lượt bỏ các thuộc tính. Trung bình AUC chỉ tính Cleveland, Hungary và VA:

| Thuộc tính bỏ | Cleveland/Hungary/VA: AUC trung bình |
|---|---:|
| Không bỏ | 0,829 |
| ca, thal | 0,830 |
| ca, thal, slope | 0,829 |

Chênh lệch lớn nhất là 0,001, nhỏ hơn mức 0,02 xem là hòa trong phép kiểm tra này. Không thấy giảm AUC đo được khi bỏ ca và thal; kết quả cũng không cô lập riêng ảnh hưởng của slope. Tuy nhiên, với cùng ngưỡng 0,391, bỏ ca/thal làm specificity đổi từ 0,451 lên 0,530 ở Cleveland, từ 0,707 xuống 0,676 ở Hungary, và từ 0,373 xuống 0,275 ở VA. AUC gần như giữ nguyên nhưng hành vi tại ngưỡng thay đổi theo cohort. Vì siêu tham số không được tune lại, và chỉ có ba cohort trong trung bình, đây là kiểm tra độ nhạy tương đối chứ không chứng minh các thuộc tính không có tín hiệu. Có thể cân nhắc bỏ ca/thal để giảm phụ thuộc vào các cột thiếu nhiều, nhưng không nên ghép bộ thuộc tính mới với ngưỡng cũ mà chưa đánh giá lại. Pipeline chính vẫn giữ nguyên trong phiên bản này.

## 5. Ứng dụng và artifacts

App tải ngưỡng từ decision_threshold trong summary.json và áp dụng trực tiếp lên predict_proba. Khi thiếu khóa metadata, app mới dùng fallback 0,5. Đầu ra trên app được trình bày là điểm sàng lọc tương đối trên thang 0–1, không phải xác suất bệnh đã hiệu chuẩn. Voting dùng class_weight cân bằng lớp; Brier 0,133 không đủ để khẳng định xác suất được hiệu chuẩn tốt. Các kết quả lần chạy và artifact:

- summary.json: cấu hình, ngưỡng, số liệu CV/holdout và số missing sau recode.
- model_comparison.csv: đầy đủ các metric nested CV của 9 ứng viên.
- loco_model_comparison.csv: so sánh AUC LOCO của SVM và Voting theo cohort.
- loco_missingness_ablation.csv: kết quả ablation với siêu tham số giữ nguyên.
- holdout_predictions.csv: nhãn thật, dự đoán và điểm mô hình của từng dòng test.
- leave_one_cohort_out.csv: metric theo cohort.
- models/heart_disease_pipeline.joblib: pipeline Voting được fit lại trên toàn bộ 920 mẫu để dùng trong app.
- reports/figures/: biểu đồ được sinh bởi script huấn luyện.

Chạy lại pipeline:

    .\.venv\Scripts\python.exe -m src.heart_disease_classification.train_model

Khởi động app:

    .\.venv\Scripts\streamlit.exe run src/heart_disease_classification/app.py

## 6. Kết luận và giới hạn

Trong lần chạy này, bốn mô hình nằm trong vùng 1 SE F1. Sau khi xem kết quả CV, quy tắc đơn giản ban đầu được đổi hậu nghiệm để so sánh SVM và Voting qua AUC LOCO ở ba cohort; phép so sánh chọn Voting nhưng không bao gồm KNN/Gradient Boosting. Holdout đạt recall 0,912 ở ngưỡng 0,391239, cùng specificity 0,720 và 23 false positive. CV Recall được tính ở ngưỡng 0,5, nên không so trực tiếp với holdout Recall. LOCO cho thấy AUC khá tốt ở Cleveland/Hungary nhưng ngưỡng cố định cho specificity thấp; VA là cohort yếu nhất.

Ablation thiếu dữ liệu tạo AUC trung bình 0,829 khi giữ tất cả thuộc tính, 0,830 khi bỏ ca/thal, và 0,829 khi bỏ thêm slope. Các chênh lệch đều dưới 0,02; phép thử không cho thấy mức giảm rõ ràng, nhưng không đủ để chứng minh các biến không có ích. Pipeline chính giữ nguyên cho lần đóng gói này.

Bộ dữ liệu cũ và khác biệt giữa các cohort hạn chế khả năng tổng quát hóa. Chưa có external validation độc lập, kiểm định tiến cứu, đánh giá calibration mới hoặc thẩm định lâm sàng. Điểm mô hình không phải xác suất bệnh thực tế và app chỉ có mục đích học tập.

## Tài liệu tham khảo

1. UCI Machine Learning Repository, Heart Disease: https://archive.ics.uci.edu/dataset/45/heart+disease
2. scikit-learn, Logistic Regression: https://scikit-learn.org/stable/modules/linear_model.html
3. scikit-learn, Decision Trees: https://scikit-learn.org/stable/modules/tree.html
4. scikit-learn, Ensemble methods: https://scikit-learn.org/stable/modules/ensemble.html
5. scikit-learn, Support Vector Machines: https://scikit-learn.org/stable/modules/svm.html
6. scikit-learn, Nearest Neighbors: https://scikit-learn.org/stable/modules/neighbors.html
7. scikit-learn, Naive Bayes: https://scikit-learn.org/stable/modules/naive_bayes.html
8. scikit-learn, f1_score: https://scikit-learn.org/stable/modules/generated/sklearn.metrics.f1_score.html
9. scikit-learn, roc_auc_score: https://scikit-learn.org/stable/modules/generated/sklearn.metrics.roc_auc_score.html
10. Streamlit, Create an app: https://docs.streamlit.io/get-started/tutorials/create-an-app
