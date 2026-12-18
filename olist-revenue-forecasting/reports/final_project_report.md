# Báo cáo Tổng kết Nghiên cứu Dự án (Final Project Report)

**Đề tài:** *"Nghiên cứu và ứng dụng các mô hình học máy trong dự báo doanh thu thương mại điện tử."*  
**Phiên bản dữ liệu:** **NovaCommerce V2 (Synthetic Dataset)** (`2021-01-01` → `2025-12-31`, `random_seed = 42`)  
**Quy ước trình bày:** Giá trị sai số/doanh thu tóm tắt hiển thị theo **triệu VND (`M`)** làm tròn `2` chữ số thập phân và tỷ lệ `%` làm tròn `2` chữ số thập phân; số đối soát nguyên và độ chính xác đầy đủ được lưu trong các tệp CSV tại `results/`.

---

## 1. Giới thiệu Bài toán

Dự báo doanh thu thương mại điện tử theo ngày hỗ trợ lập kế hoạch tồn kho, phân bổ ngân sách vận hành và điều phối năng lực giao nhận. Trong nghiên cứu này, bài toán được khung hóa thành **Time Series Forecasting** giải quyết bằng **Supervised Multi-Output Regression** cho chân trời ngắn hạn `14` ngày liên tiếp (`horizon = 14`, tần suất hằng ngày `D`), tuân thủ chặt chẽ nguyên tắc không rò rỉ dữ liệu tương lai.

---

## 2. Mục tiêu Nghiên cứu

1. Xây dựng quy trình dữ liệu sạch, nhất quán và kiểm định được toàn vẹn khóa chính/khóa ngoại cũng như công thức biến mục tiêu.
2. Phân tích đặc trưng thống kê, xu hướng đa chế độ, mùa vụ tuần/năm và tính dừng của chuỗi doanh thu 5 năm.
3. Thiết kế bộ đặc trưng lịch sử và lịch tất định theo chiến lược **Direct Multi-Output Forecasting** cho `14` ngày tiếp theo.
4. Huấn luyện, lựa chọn siêu tham số trên Validation và đánh giá độc lập trên Test Holdout đối với `5` phương pháp (`Naive Forecast`, `Seasonal Naive Forecast`, `Ridge Regression`, `Random Forest Regressor`, `XGBoost Regressor`).
5. Giải thích mô hình, phân tích lỗi, kiểm định ý nghĩa thống kê có hiệu chỉnh đa kiểm định và đóng gói thành ứng dụng dự báo Streamlit.

---

## 3. Mô tả Dataset (NovaCommerce V2)

> **Tuyên bố minh bạch:** Do doanh nghiệp không cung cấp dữ liệu nội bộ, toàn bộ dữ liệu thực nghiệm là **dữ liệu mô phỏng (synthetic data)** được thiết kế với sự hỗ trợ của AI và phát sinh tái lập bằng Python (`numpy.random.default_rng(42)`), **không** phải dữ liệu giao dịch thực tế hay dữ liệu nội bộ của công ty Beehexa.

- **Thời gian:** `2021-01-01` đến `2025-12-31` (`1,826` ngày liên tục, năm 2024 là năm nhuận).
- **Quy mô 4 bảng chuẩn hóa (`data/synthetic/`):**
  - `synthetic_products.csv`: `120` SKU thuộc `6` ngành hàng (`electronics`, `fashion`, `home_living`, `beauty`, `sports`, `books_stationery`).
  - `synthetic_orders.csv`: `349,574` đơn hàng (`delivered`: `325,316` / `93.06%`, `canceled`: `17,168` / `4.91%`, `shipped`: `4,282` / `1.22%`, `processing`: `2,808` / `0.80%`; trong đó `paid`: `331,332`). Có `155 / 1,826` ngày khuyến mãi (`is_promo_period = 1`, `8.49%`).
  - `synthetic_order_items.csv`: `566,239` dòng sản phẩm.
  - `daily_delivered_revenue.csv`: `1,826` ngày liên tục (`0` missing, `0` duplicates, `0` ngày doanh thu bằng `0`).

---

## 4. Quy trình Xử lý và Xây dựng Target (`daily_delivered_revenue`)

$$\text{daily\_delivered\_revenue}[d] = \sum_{i \in \text{ValidItems}(d)} \big(\text{quantity}_i \times \text{unit\_price}_i - \text{discount\_amount}_i\big)$$

- **Điều kiện lọc kép:** Chỉ giữ đơn hàng thỏa mãn đồng thời `order_status == "delivered"` và `payment_status == "paid"`, nhóm theo ngày đặt hàng `order_date`, **không** bao gồm phí vận chuyển (`6,013` đơn `shipped`/`processing` đã `paid` bị loại đúng quy tắc).
- **Kết quả kiểm định (`src/data/validate_synthetic_data.py`):** Đạt **PASS** ở cả 5 tầng (`validate_schema`, `validate_business_rules`, `validate_referential_integrity`, `reconcile_daily_target` khớp `0 VND diff` trên toàn bộ `1,826/1,826` ngày với tổng nguyên `436,376,558,000 VND` = `436,376.56M VND`, và `validate_temporal_integrity`).
- **Chính sách ngoại lệ:** Giữ nguyên `30` ngày vượt ngưỡng `1.5 × IQR` (`> 473.36M VND`) vì đều là giao dịch hợp lệ trong mùa khuyến mãi.
- **Định nghĩa nghiệp vụ:** Đây là giá trị hàng hóa giao thành công và thanh toán được gán **hồi cứu** về ngày đặt hàng, không phải doanh thu kế toán ghi nhận tức thời tại thời điểm đặt đơn.

---

## 5. Exploratory Data Analysis (EDA & Time Series Diagnostics)

Theo [eda_time_series_report.md](file:///D:/Filehoc/beehexa/olist-revenue-forecasting/reports/eda_time_series_report.md):
- **Phân phối:** Trung bình `238.98M VND/ngày`, trung vị `224.25M VND/ngày`, độ lệch chuẩn `95.31M VND/ngày` (`CV = 39.88%`), `Min = 45.23M VND` (`2021-02-13`), `Max = 913.56M VND` (`2025-11-12`), `Skewness = 1.0279`, `Kurtosis = 2.3402`.
- **Xu hướng đa chế độ 5 năm:** `2021` (`193.14M/ngày`) → `2022` suy giảm lưu lượng đơn (`155.25 -> 152.96 đơn/ngày`, `197.05M`) → `2023` phục hồi (`215.92M`) → `2024` mở rộng (`268.21M`) → `2025` vùng trưởng thành (`320.50M`, chững nhẹ cuối năm). Độ dốc OLS toàn kỳ `+95,653.36 VND/ngày` ($R^2 = 0.2800$, $p = 2.680\times 10^{-132}$).
- **Mùa vụ tuần & năm:** Thứ Hai–Thứ Sáu đạt `247.33M–274.92M` (cao nhất Thứ Sáu `274.92M`), Thứ Bảy–Chủ Nhật giảm xuống `190.36M–192.63M` (`Joint Wald F = 492.1885`, $p = 4.049\times 10^{-103}$). Cao điểm Th11–12 (`297.47M`) gấp **`1.41x`** giai đoạn Th1–2 (`211.67M`); ngày Promo tăng `+40.74%` trung bình (`+45.29%` trung vị) so với ngày thường.
- **Tự tương quan & tính dừng:** ACF sai phân bậc 1 giữ đỉnh dương tại các bội số của 7 (`lag 7 = 0.1790`, `lag 14 = 0.2466`, `lag 21 = 0.2210`, `lag 28 = 0.1829`); `ADF(c)` trên chuỗi gốc `p = 0.0648` và `KPSS` đều bác bỏ tính dừng, trong khi sai phân bậc 1 đạt dừng mạnh (`ADF(c) = -13.8013`, $p = 8.56\times 10^{-26}$).

---

## 6. Feature Engineering

Theo [feature_engineering_report.md](file:///D:/Filehoc/beehexa/olist-revenue-forecasting/reports/feature_engineering_report.md) và [build_features.py](file:///D:/Filehoc/beehexa/olist-revenue-forecasting/src/features/build_features.py):
- **Dataset có giám sát (`data/synthetic/features/supervised_features.csv`):** **`1,785` mẫu × `62` cột** (`1` cột `forecast_origin` từ `2021-01-28` đến `2025-12-17` sau `28` ngày warm-up, **`47` input features**, **`14` output targets** `target_horizon_01..14`).
- **5 nhóm đặc trưng (`47` cột):** `origin_calendar_features` (`14`), `future_calendar_features` (`7`, thuần lịch tất định trên `[t+1..t+14]`), `lag_features` (`5`: lag `1, 7, 14, 21, 28`), `rolling_features` (`14`: Mean/Std/Min/Max/CV cửa sổ `7, 14, 28` kết thúc tại `t`), `trend_momentum_features` (`7`).
- **Chống rò rỉ:** Loại hoàn toàn `is_promo_period` khỏi 47 đặc trưng; toàn bộ kiểm thử rò rỉ `tests/test_features_direct.py` đạt `100%`.

---

## 7. Các Mô hình Được Thử nghiệm

1. **Naive Forecast (Baseline):** Lặp lại giá trị tại gốc dự báo $\hat{y}_{t+h} = y_t$.
2. **Seasonal Naive Forecast (Baseline):** Lặp lại đúng chu kỳ 7 ngày gần nhất.
3. **Ridge Regression:** Mô hình tuyến tính chuẩn hóa đa đầu ra `Pipeline(StandardScaler, Ridge(alpha=10.0))` (chỉ fit `StandardScaler` trên lát cắt train).
4. **Random Forest Regressor:** Native multi-output bagging (`n_estimators=200, max_depth=12, min_samples_split=6, min_samples_leaf=2, max_features='sqrt'`).
5. **XGBoost Regressor:** `MultiOutputRegressor` gồm `14` bộ `XGBRegressor` độc lập cho `h = 1..14` (`n_estimators=100, max_depth=2, learning_rate=0.08, subsample=0.8, colsample_bytree=0.8, reg_lambda=5.0`).

---

## 8. Temporal Validation và Final Test

- Áp dụng **purged split `14` ngày** (`get_purged_train_mask`, mọi cửa sổ mục tiêu của tập train kết thúc $\le \text{eval\_origin}$):
  - **Training ban đầu (Fold 1):** `2021-01-28` → `2023-12-20` (`1,057` mẫu).
  - **Validation (`26` Expanding Folds × `14` ngày):** `2024-01-04` → `2025-01-01` (`364` ngày trọn năm 2024), chạy Grid Search `45` cấu hình chọn theo `Val MAE`.
  - **Final Test Holdout (`26` Rolling-Origin Windows × `14` ngày):** `2025-01-02` → `2025-12-31` (`364` ngày trọn năm 2025), đánh giá độc lập không chỉnh sửa mô hình.

---

## 9. Kết quả Đánh giá

Nguồn: [validation_summary.csv](file:///D:/Filehoc/beehexa/olist-revenue-forecasting/results/model_evaluation/validation_summary.csv), [test_summary.csv](file:///D:/Filehoc/beehexa/olist-revenue-forecasting/results/model_evaluation/test_summary.csv), [test_error_metrics_by_model.csv](file:///D:/Filehoc/beehexa/olist-revenue-forecasting/results/model_analysis/test_error_metrics_by_model.csv) và [baseline_improvement.csv](file:///D:/Filehoc/beehexa/olist-revenue-forecasting/results/model_analysis/baseline_improvement.csv):

| Mô hình | Val MAE | Val RMSE | Val MAPE | Test MAE | Test RMSE | Test MAPE | Test sMAPE | Test ME |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **XGBoost Regressor** | **57.13M** | **75.14M** | 22.51% | **68.33M** | **93.03M** | **22.99%** | **21.75%** | **-17.99M** |
| **Ridge Regression** | 59.48M | 77.29M | 23.18% | 71.65M | 98.11M | 24.00% | 22.77% | -20.46M |
| **Random Forest Regressor** | 57.82M | 75.83M | **22.50%** | 72.39M | 97.33M | 23.94% | 23.05% | -25.25M |
| Seasonal Naive Forecast | 75.37M | 97.90M | 31.11% | 96.34M | 130.75M | 34.43% | 29.91% | +1.56M |
| Naive Forecast | 81.22M | 104.46M | 36.51% | 100.56M | 129.05M | 35.41% | 33.56% | -20.33M |

- Cả 3 mô hình ML cải thiện rõ rệt so với hai baseline (`24.85%–32.05%` MAE trên Test; `Window Wilcoxon p_holm <= 7.02e-05`).
- **`XGBoost` vs `Random Forest`:** `XGBoost` thắng `20/26` windows, chênh `-4.06M` (`+5.61%`), có ý nghĩa thống kê (`p = 0.0061`, `p_holm = 0.0184`).
- **`XGBoost` vs `Ridge`:** `XGBoost` có MAE điểm thấp hơn `-3.32M` (thắng `18/26` windows), nhưng `Window Wilcoxon p = 0.0594` (`p_holm = 0.1187`) và `Moving-Block 95% CI` chứa `0` (`Ridge - XGBoost = [-0.27M, +5.69M]`, `Cluster CI = [+0.31M, +6.46M]`), nên **chưa đủ bằng chứng thống kê khẳng định `XGBoost` vượt trội tuyệt đối trước `Ridge`**.

---

## 10. Model Interpretation

Theo [model_interpretation_report.md](file:///D:/Filehoc/beehexa/olist-revenue-forecasting/reports/model_analysis/model_interpretation_report.md):
- **Chỉ số cấu trúc nội tại (`|coef|`, impurity, gain):** Cả 3 họ mô hình đều đặt nhóm `rolling_features` làm nhóm đóng góp hàng đầu (`41.39%` ở Ridge, `48.30%` ở RF, `51.68%` ở XGBoost), đứng đầu là `revenue_roll_mean_28` (`17.36%` gain ở XGBoost).
- **Permutation Importance thống nhất trên Validation 2024 (`n_repeats=15`, Phương án A mô hình cố định):** Khi hoán đổi từng cột đơn lẻ, các biến lịch không có biến thay thế (`origin_is_weekend`: `+6.23M` ở Ridge; `origin_day_of_week`: `+3.38M` ở XGBoost; `origin_day_of_week_sin`: `+1.41M` ở RF) gây tăng MAE mạnh nhất do nhóm rolling cộng tuyến bù đắp cho nhau trong cây; `time_idx` bão hòa ở `0.00M` trên cây khi vượt trần tập train trước 2024.

---

## 11. Error Analysis & Residual Diagnostics

Theo [error_analysis_report.md](file:///D:/Filehoc/beehexa/olist-revenue-forecasting/reports/model_analysis/error_analysis_report.md) và [model_generalization_analysis.md](file:///D:/Filehoc/beehexa/olist-revenue-forecasting/reports/model_analysis/model_generalization_analysis.md):
- **Promo vs Non-Promo:** Sai số trên `31` ngày khuyến mãi tăng gấp `~2.3x` (`MAE = 140.40M–153.74M`, `ME = -128.87M` đến `-135.70M`, tỷ lệ thiếu `83.87%–90.32%`) so với `333` ngày thường (`MAE = 61.62M–65.15M`). Các đỉnh cực đại gồm `2025-11-12` (`913.56M`, sai số XGBoost `-563.96M`) và dịch chuyển Tết Âm lịch `2025-01-29` (`+237.54M`).
- **Horizon `h = 1..14`:** Thiết kế Direct Multi-Output giữ sai số `h = 14` ở mức `62.40M–65.31M` MAE, không bị tích tụ sai số cuối cửa sổ.
- **Residual Diagnostics (`14_residual_diagnostics_test.png`):** Phần dư Test `n=364` lệch trái (`XGBoost Skew = -0.9280`, `Ridge Skew = -0.9861`) do các ngày Promo; ở chân trời cố định `h = 1` theo `26` gốc không chồng lấn (cách đều `14` ngày), `0/8` lag (`14d..112d`) vượt ngưỡng Bartlett 95% (`±0.384`).

---

## 12. Ứng dụng Dự báo (Task 09)

- Ứng dụng Streamlit ([app/main.py](file:///D:/Filehoc/beehexa/olist-revenue-forecasting/app/main.py)) gồm 5 trang chức năng (`Overview Dashboard`, `Revenue Forecast`, `Model Evaluation`, `Error Analysis`, `About & Methodology`), sử dụng các artifact đóng gói tại `models/production/` (`src/models/package_production_models.py`, huấn luyện lại trên `1,785` mẫu với siêu tham số đóng băng từ Validation) và tái sử dụng đúng `47` đặc trưng từ `src/features/build_features.py`.
- **Kết quả dự báo mặc định (`forecast_origin = 2025-12-31` → `2026-01-01..2026-01-14`):**
  - **`XGBoost Regressor` (mặc định Validation #1):** Tổng `5,279.75M VND` (`5,279,748,928 VND`), trung bình `377.12M VND/ngày`, cao nhất `2026-01-02` (`450.07M`), thấp nhất `2026-01-11` (`314.53M`).
  - **`Ridge Regression`:** Tổng `4,823.43M VND` (`344.53M/ngày`); **`Random Forest Regressor`:** Tổng `5,229.85M VND` (`373.56M/ngày`).

---

## 13. Kết luận

1. Quy trình **Direct Multi-Output Forecasting** kết hợp bộ `47` đặc trưng lịch sử và lịch tất định chứng minh hiệu quả vượt trội ổn định so với hai baseline cổ điển trên chuỗi đa chế độ `5` năm NovaCommerce V2.
2. **`XGBoost Regressor`** đạt sai số điểm thấp nhất trên cả Validation (`57.13M`) lẫn Test (`68.33M`) và vượt `Random Forest` có ý nghĩa thống kê (`p_holm = 0.0184`), trong khi **`Ridge Regression`** (`71.65M`) là phương án tuyến tính nhẹ, tốc độ huấn luyện cực nhanh (`0.13s`) và chưa có sự khác biệt thống kê rõ rệt so với `XGBoost` (`p_holm = 0.1187`).
3. Toàn bộ dữ liệu, mã nguồn, notebook `01–07`, kiểm toán độc lập và ứng dụng Streamlit đã được kiểm chứng nhất quán (`0` sai lệch checksum, toàn bộ kiểm thử tự động PASS).

---

## 14. Hạn chế và Hướng Phát triển

1. **Dữ liệu mô phỏng:** Kết quả gắn với bộ giả định NovaCommerce V2 (`random_seed = 42`), cần hiệu chuẩn lại trên dữ liệu giao dịch thực tế khi triển khai ở doanh nghiệp.
2. **Chỉ tiêu hồi cứu:** `daily_delivered_revenue` không phải doanh thu kế toán và chịu độ trễ xác nhận giao hàng/thanh toán.
3. **Thiếu thông tin khuyến mãi & âm lịch tương lai:** Bổ sung lịch khuyến mãi đã phê duyệt (`known future promo calendar`) và số ngày tới Tết Nguyên Đán vào `future_calendar_features` cho từng horizon là hướng cải thiện có tác động lớn nhất.
4. **Khoảng dự báo & mở rộng mô hình:** Nâng cấp sang **Quantile / Conformal Direct Multi-Output** để cung cấp khoảng tin cậy dự báo có căn cứ thống kê trong ứng dụng vận hành.
