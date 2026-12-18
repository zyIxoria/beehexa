# Báo cáo Giải thích Mô hình (Model Interpretation Report) — Task 07

**Đề tài:** Nghiên cứu và ứng dụng các mô hình học máy trong dự báo doanh thu thương mại điện tử  
**Tập huấn luyện tái khớp kiểm tra nội tại:** Tập tiền Test tuân thủ purged embargo (`2021-01-28` đến `2024-12-18`, $n = 1,421$ mẫu trước Test `2025-01-02`, dùng nguyên siêu tham số đóng băng trong `model_configurations.json`).  
**Nguồn số liệu:** `results/model_analysis/{ridge_coefficients_by_horizon,random_forest_feature_importance,xgboost_feature_importance,permutation_importance_comparison}.csv` và `reports/model_analysis/{07..10,13}_*.png`.

---

## 1. Tỷ trọng Đóng góp theo Nhóm Đặc trưng (`47` features)

| Nhóm đặc trưng | Ridge (`% |coef|`) | Random Forest (`% impurity`) | XGBoost (`% gain`) |
|---|---:|---:|---:|
| **`rolling_features` (14)** | **41.39%** | **48.30%** | **51.68%** |
| `origin_calendar_features` (14) | 31.96% | 23.51% | 21.36% |
| `trend_momentum_features` (7) | 11.19% | 16.80% | 13.15% |
| `future_calendar_features` (7) | 8.74% | 3.43% | 4.60% |
| `lag_features` (5) | 6.72% | 7.96% | 9.21% |

**Điểm hội tụ nổi bật trên chuỗi 5 năm V2:** Khi được học trên gần 4 năm lịch sử đa chế độ (`1,421` mẫu), **cả ba họ mô hình đều đặt `rolling_features` làm nhóm đóng góp số 1** (`41.39% – 51.68%`), đứng đầu là `revenue_roll_mean_28`.

---

## 2. Chi tiết 3 Họ Mô hình

### 2.1. Ridge Regression (`alpha = 10.0`)
- Top đặc trưng theo `mean |coef|` chuẩn hóa (đơn vị `triệu VND / SD`):
  1. `origin_is_weekend` (`21.02M`, đổi dấu mạnh sang `-36.71M` tại `h=7` và `-34.83M` tại `h=14` để phản ánh chu kỳ cuối tuần trùng pha).
  2. `origin_day_of_week_sin` (`20.43M`, mã hóa pha dịch thứ trong tuần).
  3. `revenue_roll_std_28` (`-17.54M`), `revenue_roll_cv_28` (`+16.13M`), `revenue_roll_mean_28` (`+15.48M`).
  4. `origin_day_of_week` (`14.77M`), `revenue_roll_std_7` (`+11.58M`), `origin_day_of_week_cos` (`13.39M`).

### 2.2. Random Forest Regressor (`n_estimators = 200, max_depth = 12, max_features = 'sqrt'`)
- **Impurity Importance (từ mô hình tiền Test 2025, `n = 1,421`):** `time_idx` (`8.02%`), `revenue_roll_mean_28` (`7.66%`), `revenue_roll_mean_14` (`5.62%`), `revenue_roll_mean_7` (`5.24%`), `revenue_roll_min_28` (`5.01%`), tiếp theo là nhóm thứ trong tuần (`3.81%–4.43%`).
- **Validation Permutation Importance theo Phương án Mô hình Cố định (Option A — Giới hạn phạm vi):**
  - Trong `extract_rf_feature_importance()`, một mô hình Random Forest **cố định** được huấn luyện trước năm Validation (`forecast_origin <= 2023-12-20`) và tính permutation importance ($n_{\text{repeats}} = 15$) trên toàn bộ gốc ngày của năm 2024 (`2024-01-03 .. 2024-12-18`, tuyệt đối không chạm tập Test 2025).
  - Kết quả cho thấy nhóm chu kỳ thứ trong tuần (`origin_day_of_week_sin`: `+1.41M`, `cos`: `+1.21M`, `day_of_week`: `+1.05M` MAE) đóng góp trực tiếp vào độ chính xác của mô hình cố định đó, còn `time_idx` có permutation importance tiệm cận `0` (`0.00M`) vì mọi gốc năm 2024 đều vượt trần `time_idx` của tập trước 2024 nên hoán vị `time_idx` vẫn rơi vào cùng nhánh lá cuối.
  - **Lưu ý phương pháp:** Kết quả này chỉ mô tả độ nhạy của **một mô hình cố định tiền Validation trên tập gốc năm 2024**, **không** đại diện cho giá trị trung bình hoặc độ ổn định của feature importance qua cả 26 expanding folds hoặc qua mọi giai đoạn thị trường.

### 2.3. XGBoost Regressor (`MultiOutputRegressor` gồm 14 `XGBRegressor`, `max_depth = 2`)
- **Top đặc trưng theo Mean Gain Importance:**
  1. `revenue_roll_mean_28` (**17.36%** toàn cục, lên tới **22.40%** ở `h=7`).
  2. `revenue_roll_mean_14` (**7.84%**, đóng vai trò chủ lực ở `h=1` với **17.16%**).
  3. `time_idx` (`6.01%`), `revenue_roll_mean_7` (`5.15%`, mạnh ở `h=1`: `11.05%`), `revenue_roll_min_28` (`4.57%`), `origin_week_of_year` (`4.10%`), `origin_day_of_week_cos` (`3.92%`), `origin_day_of_week` (`3.58%`).

---

## 3. Permutation Importance Thống nhất trên Validation 2024 (Task 08 — 3 Họ Mô hình)

Để khắc phục khác biệt thang đo giữa `|coef|` (Ridge), `impurity` (RF) và `gain` (XGBoost), hàm `extract_all_models_permutation_importance()` huấn luyện **một lần cố định** cả 3 mô hình trên tập tiền Validation (`origin <= 2023-12-20`, với `Ridge` dùng `Pipeline(StandardScaler, Ridge)` chỉ fit `StandardScaler` trên tập train) và đo mức tăng `MAE` trên **cùng tập gốc ngày Validation 2024** (`n_repeats = 15`, `random_state = 42`, không chạm Test 2025; nguồn [permutation_importance_comparison.csv](file:///D:/Filehoc/beehexa/olist-revenue-forecasting/results/model_analysis/permutation_importance_comparison.csv) và biểu đồ [13_permutation_importance_all_models.png](file:///D:/Filehoc/beehexa/olist-revenue-forecasting/reports/model_analysis/13_permutation_importance_all_models.png)):

| Mô hình (Baseline Val MAE cố định) | Top #1 (MAE Increase) | Top #2 | Top #3 | Top `rolling_features` | `time_idx` |
|---|---|---|---|---|---|
| **Ridge Regression** (`60.59M`) | `origin_is_weekend` (`+6.23M ± 0.26M`) | `origin_day_of_week_sin` (`+5.12M ± 0.31M`) | `revenue_roll_std_28` (`+3.24M ± 0.40M`) | `roll_std_28` (`+3.24M`), `roll_cv_28` (`+2.44M`), `roll_mean_28` (`+2.25M`) | `+0.03M` (#43) |
| **Random Forest** (`65.41M`) | `origin_day_of_week_sin` (`+1.41M ± 0.10M`) | `origin_day_of_week_cos` (`+1.21M ± 0.08M`) | `origin_week_of_year` (`+1.16M ± 0.10M`) | `roll_mean_7` (`+0.16M`, #10) | `0.00M` (#36) |
| **XGBoost** (`62.28M`) | `origin_day_of_week` (`+3.38M ± 0.10M`) | `origin_week_of_year` (`+2.40M ± 0.14M`) | `origin_day_of_week_sin` (`+1.82M ± 0.13M`) | `roll_mean_28` (`+0.29M`, #7) | `0.00M` (#34) |

**Diễn giải bổ sung từ Permutation Importance thống nhất:**
1. **Hiệu ứng cộng tuyến của nhóm `rolling_features`:** Khi chỉ hoán đổi **từng đặc trưng riêng lẻ**, các biến lịch không thay thế được nhau (`origin_day_of_week`, `origin_is_weekend`, `sin/cos`, `origin_week_of_year`) tạo ra suy giảm MAE lớn nhất ở cả 3 mô hình (`XGBoost` lên tới `+3.38M`, `Ridge` lên tới `+6.23M`), trong khi `revenue_roll_mean_28` giảm nhẹ hơn (`+0.29M` ở XGBoost) do các biến tương quan cao như `roll_mean_14`, `roll_mean_7` và `lag_1` giữ lại phần lớn thông tin mức nền trong mô hình cây.
2. **Phạm vi mô hình cố định (Option A):** `time_idx` có permutation importance `0.00M` trên cả `XGBoost` và `RF` vì mọi gốc Validation 2024 nằm vượt ngưỡng trần `time_idx` của tập trước 2024 (bão hòa lá cuối), và nhỏ (`+0.03M`) ở `Ridge` do sai số dịch tịnh tiến không đổi thứ tự dự báo giữa các ngày nhiều bằng thứ/tuần. Kết quả này **không** phản ánh độ ổn định trên `26` expanding folds và **không** mang nghĩa quan hệ nhân quả.

*(Lưu ý: Hệ số hồi quy và feature importance chỉ mô tả cơ chế dự báo điều kiện trong không gian đặc trưng lịch sử, không phải quan hệ nhân quả.)*
