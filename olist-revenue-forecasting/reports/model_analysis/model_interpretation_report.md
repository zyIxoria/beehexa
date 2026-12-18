# Báo cáo Giải thích Mô hình (Model Interpretation Report) — Task 07

**Đề tài:** Nghiên cứu và ứng dụng các mô hình học máy trong dự báo doanh thu thương mại điện tử  
**Tập huấn luyện tái khớp kiểm tra nội tại:** Tập tiền Test tuân thủ purged embargo (`2021-01-28` đến `2024-12-18`, $n = 1,421$ mẫu trước Test `2025-01-02`, dùng nguyên siêu tham số đóng băng trong `model_configurations.json`).  
**Nguồn số liệu:** `results/model_analysis/{ridge_coefficients_by_horizon,random_forest_feature_importance,xgboost_feature_importance}.csv` và `reports/model_analysis/07..10_*.png`.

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

*(Lưu ý: Hệ số hồi quy và feature importance chỉ mô tả cơ chế dự báo điều kiện trong không gian đặc trưng lịch sử, không phải quan hệ nhân quả.)*
