# Báo cáo Model Training & Temporal Validation (Task 06)

> **Phạm vi:** Báo cáo tổng hợp quy trình huấn luyện, tinh chỉnh siêu tham số và đánh giá dự báo đệ quy 14 ngày trên Expanding Window Validation cho 5 mô hình ứng viên trong đề tài *"Nghiên cứu và ứng dụng các mô hình học máy trong dự báo doanh thu thương mại điện tử"*. Toàn bộ số liệu được xuất trực tiếp từ [06_model_training_validation.ipynb](../notebooks/06_model_training_validation.ipynb). **Chưa thực hiện đánh giá trên tập Test (`2018-06-13`–`2018-08-21`)** — tập Test được giữ nguyên vẹn cho Task 07.

---

## 1. Mục tiêu huấn luyện mô hình

Xây dựng và đánh giá công bằng quy trình huấn luyện 2 mô hình cơ sở (Naive Forecast, Seasonal Naive Forecast) và 3 mô hình học máy có giám sát (Ridge Regression, Random Forest Regressor, XGBoost Regressor) cho bài toán dự báo `daily_delivered_revenue` (`BRL`) trong **14 ngày liên tiếp** theo chiến lược **Recursive One-step-ahead Forecasting**, từ đó lựa chọn cấu hình mô hình tối ưu trên Validation phục vụ đánh giá độc lập ở Task 07.

---

## 2. Dữ liệu và các đặc trưng sử dụng

- **Dữ liệu gốc sạch (Task 03):** [daily_delivered_revenue.csv](../data/processed/daily_delivered_revenue.csv) (`594` ngày liên tục từ `2017-01-05` đến `2018-08-21`, tổng `13,105,072.33 BRL`, trung bình `22,062.41 BRL/ngày`).
- **Dữ liệu học có giám sát (Task 05):** [supervised_features.csv](../data/features/supervised_features.csv) gồm **566 dòng × 32 cột** (`2017-02-02` đến `2018-08-21`, `0` missing, `0` inf, `0` duplicate), gồm:
  - `1` cột ngày: `order_purchase_timestamp`
  - **`30` đặc trưng đầu vào** thuộc 4 nhóm: `7` lag features (`1, 2, 3, 7, 14, 21, 28`), `12` rolling statistical features đã `.shift(1)` (`mean, std, min, max` trên cửa sổ `7, 14, 28` ngày), `10` calendar features (`day_of_week`, `is_weekend`, `day_of_month`, `month`, `quarter`, `day_of_year`, `day_of_week_sin/cos`, `month_sin/cos`), và `1` `time_idx`.
  - `1` biến mục tiêu: `daily_delivered_revenue`.
- **Giới hạn diễn giải biến mục tiêu:** `daily_delivered_revenue` là tổng `order_items.price` (loại trừ `freight_value`, không dùng `payment_value`) của các đơn `order_status == "delivered"`, được quy gán hồi cứu về ngày đặt mua `order_purchase_timestamp`. Đây là chỉ tiêu phân tích hồi cứu, **không** phải doanh thu kế toán ghi nhận tại thời điểm đặt hàng và **không** quan sát được đầy đủ trạng thái `delivered` ngay tại forecast origin.

---

## 3. Chiến lược chia Training, Validation và Test

Áp dụng chia tách nghiêm ngặt theo trình tự thời gian (không random shuffle):

| Tập dữ liệu | Ngày bắt đầu | Ngày kết thúc | Số ngày | Mục đích |
| :--- | :---: | :---: | ---: | :--- |
| **Training ban đầu** | `2017-02-02` | `2018-04-03` | `426` | Huấn luyện ban đầu cho Fold 1 |
| **Validation** | `2018-04-04` | `2018-06-12` | `70` | 5 cửa sổ Expanding Window Validation (5 × 14 ngày) chọn mô hình & siêu tham số |
| **Test (giữ nguyên)** | `2018-06-13` | `2018-08-21` | `70` | Dành riêng cho đánh giá khách quan cuối cùng ở Task 07 |

---

## 4. Phương pháp Expanding Window Validation

Thực hiện **5 fold Validation liên tiếp, không chồng lấn**, mỗi fold dự báo đúng `14` ngày:

| Fold | `forecast_origin` | Cửa sổ Validation (`val_start` → `val_end`) | Số dòng train |
| :---: | :---: | :---: | ---: |
| 1 | `2018-04-03` | `2018-04-04` → `2018-04-17` | `426` |
| 2 | `2018-04-17` | `2018-04-18` → `2018-05-01` | `440` |
| 3 | `2018-05-01` | `2018-05-02` → `2018-05-15` | `454` |
| 4 | `2018-05-15` | `2018-05-16` → `2018-05-29` | `468` |
| 5 | `2018-05-29` | `2018-05-30` → `2018-06-12` | `482` |

Tại mỗi fold, mô hình chỉ được huấn luyện trên các quan sát có `order_purchase_timestamp <= forecast_origin`, và hoàn toàn không tiếp xúc với target thực tế trong 14 ngày Validation khi tạo đặc trưng dự báo.

---

## 5. Nguyên lý của 5 mô hình

1. **Naive Forecast:** Lấy giá trị thực tế gần nhất tại `forecast_origin` ($y_t$) làm dự báo cho cả 14 ngày tiếp theo ($\hat{y}_{t+h} = y_t$).
2. **Seasonal Naive Forecast:** Lấy giá trị cùng thứ của tuần trước đó theo chu kỳ 7 ngày ($\hat{y}_{t+h} = y_{t+h-7k}$, lặp lại tuần ngay trước `forecast_origin` cho tuần 1 và tuần 2).
3. **Ridge Regression:** Mô hình hồi quy tuyến tính có điều chuẩn L2 (`Pipeline(StandardScaler(), Ridge(alpha))`), xử lý đa cộng tuyến giữa các lag/rolling và cho phép ngoại suy tuyến tính khi mức doanh thu thay đổi theo thời gian; lưới `alpha` $\in \{0.01, 0.1, 1.0, 10.0, 100.0\}$.
4. **Random Forest Regressor:** Tập hợp cây quyết định bagging (`random_state=42`, `n_jobs=1`), nắm bắt quan hệ phi tuyến và tương tác đặc trưng; lưới 12 cấu hình (`n_estimators` $\in \{100, 200\}$, `max_depth` $\in \{5, 10, \text{None}\}$, `min_samples_leaf` $\in \{2, 4\}$).
5. **XGBoost Regressor:** Mô hình gradient boosting trên cây quyết định có điều chuẩn (`random_state=42`, `subsample=0.8`, `colsample_bytree=0.8`), học phần dư tuần tự; lưới 18 cấu hình (`n_estimators` $\in \{100, 200\}$, `max_depth` $\in \{2, 3, 5\}$, `learning_rate` $\in \{0.03, 0.05, 0.1\}$).

---

## 6. Cách triển khai Recursive 14-day Forecasting

Cài đặt tại [recursive.py](../src/forecasting/recursive.py) (`build_single_step_features` và `recursive_forecast_model`):
1. Tại `forecast_origin`, khởi tạo lịch sử tạm thời gồm chuỗi doanh thu thực tế đến hết `forecast_origin`.
2. Ở bước $h = 1 \dots 14$, hàm `build_single_step_features` tính chính xác `30` đặc trưng cho ngày $t+h$ từ 28 giá trị gần nhất trong lịch sử tạm thời (gồm lịch sử thực tế trước origin và các giá trị $\hat{y}$ đã dự báo ở bước $1 \dots h-1$), đặc trưng lịch của ngày $t+h$ và `time_idx`.
3. Dự báo $\hat{y}_{t+h}$, nối vào lịch sử tạm thời và lặp lại cho đến hết 14 ngày.

**Kiểm chứng an toàn (Unit Tests):**
- `build_single_step_features` khớp tuyệt đối với toàn bộ `566 × 30` giá trị đặc trưng của Task 05 (`max_diff = 1.90e-10`).
- Thử nghiệm làm nhiễu toàn bộ target tương lai (`> origin`) lên `999,999,999.0 BRL` cho kết quả dự báo 14 ngày không thay đổi (`atol = 0.0`).

---

## 7. Chỉ số đánh giá (`MAE`, `RMSE`, `sMAPE`)

Cài đặt tại [metrics.py](../src/evaluation/metrics.py):
- **MAE:** $\frac{1}{n}\sum |y_i - \hat{y}_i|$ (`BRL`).
- **RMSE:** $\sqrt{\frac{1}{n}\sum (y_i - \hat{y}_i)^2}$ (`BRL`, phạt nặng sai số lớn).
- **sMAPE:** $\frac{100\%}{n}\sum \frac{|y_i - \hat{y}_i|}{(|y_i| + |\hat{y}_i|)/2}$ (`0–200%`), xử lý an toàn trường hợp mẫu số bằng `0` (`np.divide(..., out=zeros, where=denom != 0)`).

---

## 8. Bảng kết quả Validation (Trung bình và độ lệch chuẩn qua 5 Folds)

Nguồn dữ liệu: [validation_metrics.csv](validation/validation_metrics.csv), [model_comparison.csv](validation/model_comparison.csv), [fold_metrics.csv](validation/fold_metrics.csv).

| Xếp hạng | Mô hình | Siêu tham số tốt nhất (theo `RMSE_mean`) | `MAE` TB ± Std (BRL) | `RMSE` TB ± Std (BRL) | `sMAPE` TB ± Std (%) | Chênh `MAE` vs Naive | Chênh `RMSE` vs Naive |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **1** | **Ridge Regression** | `{"alpha": 0.1}` | **`6,648.60 ± 2,492.63`** | **`7,965.00 ± 2,780.28`** | **`21.44% ± 8.75%`** | **`-29.12%`** | **`-28.22%`** |
| 2 | XGBoost Regressor | `{"n_estimators": 100, "max_depth": 5, "learning_rate": 0.03, "subsample": 0.8, "colsample_bytree": 0.8}` | `8,130.63 ± 3,479.51` | `9,545.42 ± 3,567.55` | `26.55% ± 12.22%` | `-13.33%` | `-13.98%` |
| 3 | Random Forest Regressor | `{"n_estimators": 200, "max_depth": 5, "min_samples_leaf": 4}` | `8,325.81 ± 4,441.28` | `9,751.39 ± 4,262.53` | `26.83% ± 15.17%` | `-11.24%` | `-12.12%` |
| 4 | Seasonal Naive Forecast | `{}` | `9,582.32 ± 5,208.55` | `10,994.94 ± 5,396.82` | `31.94% ± 17.79%` | `+2.15%` | `-0.91%` |
| 5 | Naive Forecast | `{}` | `9,380.64 ± 5,100.65` | `11,096.16 ± 4,610.40` | `28.96% ± 16.70%` | `0.00%` | `0.00%` |

### Kết quả chi tiết theo từng Fold (`MAE` / `RMSE`, đơn vị `BRL`)

| Mô hình | Fold 1 (`04-04..04-17`) | Fold 2 (`04-18..05-01`) | Fold 3 (`05-02..05-15`) | Fold 4 (`05-16..05-29`) | Fold 5 (`05-30..06-12`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Ridge Regression** | `5,197.96` / `6,284.41` | `4,958.81` / `6,186.79` | `9,220.14` / `11,376.99` | **`9,494.16` / `10,566.25`** | **`4,371.95` / `5,410.53`** |
| **XGBoost Regressor** | `4,332.56` / **`5,426.49`** | `4,649.14` / `6,081.79` | `10,910.94` / `12,395.73` | `11,799.76` / `13,057.39` | `8,960.75` / `10,765.71` |
| **Random Forest** | **`4,086.07`** / `5,467.56` | **`4,308.65`** / `5,648.59` | `9,896.35` / `11,597.45` | `14,828.62` / `15,541.11` | `8,509.33` / `10,502.23` |
| **Seasonal Naive** | `5,814.68` / `6,729.62` | `4,371.10` / **`5,620.56`** | **`9,005.55` / `10,789.50`** | `17,614.09` / `19,151.72` | `11,106.19` / `12,683.33` |
| **Naive Forecast** | `6,892.11` / `8,586.92` | `6,921.37` / `8,122.41` | `9,127.92` / `10,917.33` | `18,235.47` / `19,114.74` | `5,726.33` / `8,739.41` |

![So sánh MAE trên Validation](validation/01_model_comparison_mae.png)

![So sánh RMSE trên Validation](validation/02_model_comparison_rmse.png)

![So sánh sMAPE trên Validation](validation/03_model_comparison_smape.png)

---

## 9. Phân tích từng mô hình (Overfitting, Horizon & Độ ổn định)

### 9.1. Chẩn đoán Overfitting (`Train 1-step` vs `Validation 14-day recursive`)

| Mô hình | `Train 1-step MAE` | `Val 14d MAE` | `Train 1-step RMSE` | `Val 14d RMSE` | Tỷ lệ `Val/Train RMSE` |
| :--- | ---: | ---: | ---: | ---: | :---: |
| **Ridge Regression** | `3,654.31` | `6,648.60` | `6,796.98` | `7,965.00` | **`1.17x`** |
| **Random Forest Regressor** | `2,822.03` | `8,325.81` | `5,800.44` | `9,751.39` | `1.68x` |
| **XGBoost Regressor** | `1,977.79` | `8,130.63` | `3,023.79` | `9,545.42` | **`3.16x`** |

- **Ridge Regression (`alpha=0.1`):** Có khoảng cách khái quát hóa nhỏ nhất (`1.17x`), độ lệch chuẩn qua các fold thấp nhất (`MAE_std = 2,492.63`, `RMSE_std = 2,780.28`), và ổn định tốt trên toàn bộ tầm 14 ngày (`MAE` bước 1 = `6,105.34`, bước 7 = `7,172.80`, bước 14 = `4,651.12`). Lý do là mô hình tuyến tính có thể ngoại suy mượt theo `time_idx` và mức nền `rolling/lag` ở vùng doanh thu cao năm 2018.
- **XGBoost Regressor (`n=100, depth=5, lr=0.03`):** Khớp tập huấn luyện rất sát (`Train RMSE = 3,023.79`), nhưng khi dự báo đệ quy 14 ngày sai số tăng lên `3.16x` (`9,545.42`), cho thấy dấu hiệu overfitting trên tập dữ liệu ~450 dòng và hạn chế ngoại suy của mô hình cây khi dự báo lặp.
- **Random Forest Regressor (`n=200, depth=5, min_samples_leaf=4`):** Dự báo bước 1 rất tốt (`MAE` bước 1 = `4,476.25`, thấp nhất ở bước 1), nhưng nhanh chóng suy giảm ở các bước xa hơn (`MAE` bước 7 = `10,023.03`, bước 14 = `8,482.01`) do cây quyết định bị chặn trong miền giá trị lá huấn luyện và có xu hướng kéo về trung bình khi đệ quy.
- **Baselines (`Naive` & `Seasonal Naive`):** Hoạt động chấp nhận được ở các tuần ổn định (Fold 1–3), nhưng chịu sai số rất lớn ở Fold 4 (`17.6k–18.2k` MAE) khi ngay trước `forecast_origin` (`2018-05-15`) xuất hiện đỉnh doanh thu giữa tháng 05, khiến dự báo lặp giữ mức quá cao trong cả 14 ngày sau đó.

![Actual vs Predicted trên 5 Validation Windows](validation/04_actual_vs_predicted_validation.png)

![Sai số theo Horizon 1 đến 14](validation/05_horizon_error_1_to_14.png)

![Hiệu suất qua 5 Validation Folds](validation/06_fold_performance.png)

---

## 10. So sánh Baseline và Machine Learning

- Cả 3 mô hình Machine Learning đều vượt qua cả `Naive Forecast` và `Seasonal Naive Forecast` trên trung bình 5 folds cho cả 3 chỉ số `MAE`, `RMSE` và `sMAPE`.
- **Ridge Regression** cải thiện mạnh nhất: giảm **`29.12%` MAE** và **`28.22%` RMSE** so với Naive, giảm **`30.62%` MAE** và **`27.56%` RMSE** so với Seasonal Naive.
- **XGBoost** và **Random Forest** cải thiện khiêm tốn hơn (`~11%–15%`), và ở một số fold (Fold 3) có sai số cao hơn Seasonal Naive, chứng minh rằng mô hình phức tạp hơn không mặc nhiên vượt trội trên chuỗi thời gian ngắn dạng bảng khi dùng dự báo đệ quy.

---

## 11. Lựa chọn mô hình dựa trên Validation

Dựa hoàn toàn trên kết quả 5-fold Expanding Window Validation (không dùng tập Test):
- **Mô hình được lựa chọn làm ứng viên dẫn đầu (Primary Selected Model):** **`Ridge Regression` (`alpha = 0.1`)** — đạt hạng 1 đồng thời trên cả `MAE` (`6,648.60`), `RMSE` (`7,965.00`), `sMAPE` (`21.44%`) và độ ổn định liên fold thấp nhất.
- Cả 3 mô hình ML với bộ siêu tham số tốt nhất đã được huấn luyện trên toàn bộ dữ liệu đến hết Validation (`2017-02-02` đến `2018-06-12`, `496` dòng) và lưu thành công tại `models/{ridge,random_forest,xgboost}/model.joblib` (kèm `metadata.json`), đã kiểm tra nạp lại bằng `joblib.load` với sai lệch bằng `0.0`.

---

## 12. Hạn chế và các vấn đề cần tiếp tục đánh giá ở Task 07

1. **Quy mô cửa sổ Validation:** `70` ngày (`04/04/2018`–`12/06/2018`) chứa một số đợt biến động mạnh (giữa tháng 05/2018 ở Fold 4), nên cần kiểm tra xem ưu thế của Ridge có tiếp tục duy trì trên **70 ngày tập Test (`13/06/2018`–`21/08/2018`)** hay không.
2. **Tích lũy sai số đệ quy & giới hạn cây quyết định:** Mô hình cây có xu hướng tụt hạng ở bước dự báo xa (`7–14`); cần đánh giá chi tiết phân rã sai số theo horizon trên tập Test ở Task 07.
3. **Bản chất hồi cứu của biến mục tiêu:** Luôn lưu ý `daily_delivered_revenue` là giá trị hàng hóa hồi cứu theo ngày đặt hàng, không phải doanh thu kế toán thời gian thực.
