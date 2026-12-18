# Báo cáo Phân tích Lỗi (Error Analysis Report) — Task 07

**Đề tài:** Nghiên cứu và ứng dụng các mô hình học máy trong dự báo doanh thu thương mại điện tử  
**Dữ liệu:** NovaCommerce V2 (`2021-01-01` đến `2025-12-31`, `1,826` ngày, `random_seed = 42`)  
**Tập đánh giá Test:** `26` Rolling-Origin Windows × `14` ngày trọn năm 2025 (`2025-01-02` đến `2025-12-31`, $n = 364$ ngày).  
**Notebook & Artifacts:** [notebooks/07_error_analysis_model_interpretation.ipynb](file:///D:/Filehoc/beehexa/olist-revenue-forecasting/notebooks/07_error_analysis_model_interpretation.ipynb), `results/model_analysis/*.csv`, biểu đồ `01..12` trong `reports/model_analysis/` (bao gồm [05_actual_vs_predicted_2025_detail.png](file:///D:/Filehoc/beehexa/olist-revenue-forecasting/reports/model_analysis/05_actual_vs_predicted_2025_detail.png)).

*(Quy ước định dạng: giá trị VND trình bày theo **triệu VND (`M`)** làm tròn 2 chữ số thập phân; tỷ lệ `%` làm tròn 2 chữ số thập phân; dữ liệu chính xác gốc nằm trong `results/model_analysis/*.csv`.)*

---

## 1. Quy ước Dấu Sai số & Chỉ số Tổng hợp trên Test 2025 (`364` ngày)

Với $\text{signed\_error} = \hat{y} - y$ (âm = dự báo thiếu, dương = dự báo thừa):

| Mô hình | MAE (M VND) | RMSE (M VND) | MAPE (%) | sMAPE (%) | ME (M VND) | Underpredict Rate (%) | Overpredict Rate (%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **XGBoost Regressor** | **68.33M** | **93.03M** | **22.99%** | **21.75%** | **-17.99M** | 52.47% | 47.53% |
| **Ridge Regression** | 71.65M | 98.11M | 24.00% | 22.77% | -20.46M | 54.12% | 45.88% |
| **Random Forest Regressor** | 72.39M | 97.33M | 23.94% | 23.05% | -25.25M | 58.24% | 41.76% |
| Seasonal Naive Forecast | 96.34M | 130.75M | 34.43% | 29.91% | +1.56M | 54.40% | 45.60% |
| Naive Forecast | 100.56M | 129.05M | 35.41% | 33.56% | -20.33M | 57.42% | 42.58% |

**Nhận xét:**
- Trên trọn 364 ngày năm 2025 (`actual_mean = 320.50M VND`), cả 3 mô hình ML đều có thiên hướng hơi **dự báo thiếu** (`ME` từ `-17.99M` đến `-25.25M`), chủ yếu do các đợt khuyến mãi lớn chưa quan sát trước tại gốc dự báo.
- **`XGBoost Regressor`** đạt hạng #1 trên cả 4 chỉ số `MAE`, `RMSE`, `MAPE`, `sMAPE` và có độ lệch trung bình (`|ME|`) nhỏ nhất trong 3 mô hình ML.

---

## 2. Phân tích Sai số theo Trạng thái Khuyến mãi (`333` ngày Non-Promo vs `31` ngày Promo)

| Nhóm ngày | Số ngày | Actual Mean | XGB MAE / MAPE / ME | Ridge MAE / MAPE / ME | RF MAE / MAPE / ME |
|---|---:|---:|---|---|---|
| **Non-Promo** | 333 | 308.83M | **61.62M** / **22.47%** / **-7.67M** | 64.01M / 23.34% / -9.77M | 65.15M / 23.34% / -14.97M |
| **Promo** | 31 | 445.81M | **140.40M** / **28.50%** / **-128.87M** | 153.74M / 31.08% / -135.22M | 150.26M / 30.48% / -135.70M |

1. **Chênh lệch ~2.3x giữa Promo và Non-Promo:** Vì `is_promo_period` không nằm trong 47 đặc trưng đầu vào, tỷ lệ dự báo thiếu trên `31` ngày khuyến mãi lên tới `83.87%–90.32%` (`ME = -128.87M` đến `-135.70M`).
2. **Các ngày sai số lớn nhất của `XGBoost` trên Test 2025:**
   - Đỉnh Q4 không báo trước: `2025-11-12` (11.11, Thứ Tư, Promo): thực tế `913.56M`, dự báo `349.60M`, sai số `-563.96M`; `2025-11-11` (`-309.18M`); `2025-11-27` Black Friday (`-287.37M`).
   - Đột biến ngoài khuyến mãi & dịch chuyển Tết Nguyên Đán: `2025-07-15` (thực tế `588.76M`, sai số `-268.99M`), `2025-01-24` (cao điểm cận Tết, sai số `-254.61M`), và `2025-01-29` (Mùng 1 Tết Ất Tỵ, thực tế `73.88M`, dự báo `311.42M`, dư `+237.54M` do lịch Tết dịch chuyển theo âm lịch).

---

## 3. Phân tích theo Thứ trong tuần và Horizon (`h = 1..14`)

- **Theo thứ (`test_error_by_weekday.csv`):** Thứ Sáu (`actual_mean = 368.52M`) có sai số tuyệt đối lớn nhất (`XGB MAE = 80.58M`, `RF = 80.89M`, `Ridge = 82.56M`) do trùng đỉnh cuối tuần làm việc và Black Friday; Chủ Nhật (`261.35M`) đạt `XGB MAE = 52.21M` (`MAPE = 19.85%`), tốt hơn đáng kể so với `Ridge` ở cuối tuần (Thứ Bảy `MAPE = 32.43%` cho `Ridge` vs `27.67%` cho `XGBoost`).
- **Theo horizon:**
  - `h = 1`: `Ridge = 57.28M`, `XGBoost = 57.31M` (`RMSE = 71.09M`, `MAPE = 22.03%`), `RF = 60.49M` (baseline `84.31M–97.42M`).
  - `h = 7`: `Ridge = 80.66M`, `XGBoost = 82.18M`, `RF = 82.34M` (chịu ảnh hưởng mạnh từ ngày `11.11–11.12` rơi trúng `h=6,7` của Window 23).
  - `h = 14`: ba mô hình ML duy trì `62.40M–65.31M` MAE (baseline `98.46M`), không xảy ra bùng nổ sai số ở cuối cửa sổ `14` ngày nhờ thiết kế Direct Multi-Output.
