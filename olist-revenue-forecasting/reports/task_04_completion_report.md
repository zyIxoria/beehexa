# Báo cáo Hoàn thành Task 04 — EDA & Time Series Diagnostics (Synthetic-Only)

> **Ngày hoàn thành:** `2026-12-18`  
> **Dự án:** *Nghiên cứu và ứng dụng các mô hình học máy trong dự báo doanh thu thương mại điện tử* (`D:\Filehoc\beehexa\olist-revenue-forecasting`)  
> **Phạm vi:** Chỉ hoàn thành **Task 04 — EDA & Time Series Diagnostics**; không thực hiện Task 05 trở đi.

---

## 1. Files Created

- [notebooks/04_eda_time_series_diagnostics.ipynb](file:///D:/Filehoc/beehexa/olist-revenue-forecasting/notebooks/04_eda_time_series_diagnostics.ipynb) — Notebook EDA & Chẩn đoán chuỗi thời gian gồm 11 section.
- [reports/eda_time_series_report.md](file:///D:/Filehoc/beehexa/olist-revenue-forecasting/reports/eda_time_series_report.md) — Báo cáo EDA bằng tiếng Việt gồm 12 mục kèm liên kết biểu đồ.
- [reports/task_04_completion_report.md](file:///D:/Filehoc/beehexa/olist-revenue-forecasting/reports/task_04_completion_report.md) — Báo cáo nghiệm thu Task 04 này.
- `8` biểu đồ PNG (>= 150 DPI) trong `reports/eda/`:
  1. `01_target_distribution.png` (183,607 B)
  2. `02_trend_analysis.png` (388,670 B)
  3. `03_monthly_quarterly_trend.png` (158,494 B)
  4. `04_seasonality_patterns.png` (174,825 B)
  5. `05_ts_decomposition_period7.png` (509,101 B)
  6. `06_acf_pacf_diagnostics.png` (145,801 B)
  7. `07_volatility_analysis.png` (504,288 B)
  8. `08_outlier_analysis.png` (233,945 B)

---

## 2. Files Modified

- **Không có** file mã nguồn (`src/`), cấu hình (`config.json`), dữ liệu (`data/synthetic/raw/`, `data/synthetic/processed/`) hay `tests/` nào bị chỉnh sửa trong Task 04.

---

## 3. Các phân tích đã thực hiện

1. Kiểm chứng toàn vẹn dữ liệu đầu vào trước EDA (`validate_temporal_integrity`).
2. Phân tích phân phối target (`Histogram`, `KDE`, `Boxplot`, `ECDF`, `Q-Q plot`, `Skewness`, `Kurtosis`, `Jarque-Bera`).
3. Phân tích xu hướng đa cấp độ (`Daily`, `Weekly`, `Monthly`, `Quarterly YoY`, `Half-year`, `OLS linear slope`, `MA7`/`MA30` cho trực quan hóa).
4. Phân tích mùa vụ (`Weekly` kèm `OLS + HAC maxlags=7` + `Wald` + `Holm-Bonferroni`, `Monthly YoY`, `Quarterly`, `Nov–Dec` vs `Jan–Feb`, mô tả `is_promo_period`).
5. Phân rã chuỗi thời gian `period = 7` (đối chiếu `Additive` vs `Multiplicative`).
6. Chẩn đoán `ACF (1–35)`, `PACF ywm (1–30)` và `Ljung-Box` trên cả chuỗi gốc lẫn sai phân bậc 1.
7. Kiểm định tính dừng `ADF` (`'c'`, `'ct'`) và `KPSS` (`'c'`, `'ct'`) trên `Original`, `First Diff (d=1)` và `Seasonal Diff (d=7)`.
8. Phân tích biến động (`Rolling Std 7/14/30`, `Rolling CV 30d`, `Daily % Change`, so sánh `2023` vs `2024`).
9. Phân tích `17` ngày ngoại lai (`1.5 × IQR`, `|Z| > 3`, phân loại promo-driven vs genuine non-promo spikes).
10. Tổng hợp `Forecasting Implications` cho bài toán 14 ngày (không chọn mô hình cuối).

---

## 4. Các kết quả thống kê trọng yếu

- **Dataset:** `731` ngày (`2023-01-01` → `2024-12-31`), tổng `174,551,663,000` VND, Mean `238,784,764.71` VND, Median `226,382,000` VND, Std `89,253,054.43` VND (`CV = 37.38%`), Skewness `1.3669`, Kurtosis `4.1689`.
- **Trend:** OLS slope `+213,220.23 VND/ngày` (`r = 0.5045`, `p = 1.891e-48`), tăng YoY từ `+22.45%` (`Q4`) đến `+39.41%` (`Q3`).
- **Weekly & Promo:** `Sat/Sun` thấp hơn `Mon` (`-71.76M` / `-75.63M`, `Holm p = 0.0000`, `HAC Wald F = 260.31`, `p = 2.562e-53`). `44` ngày promo cao hơn `687` ngày thường `+54.25%` Mean (`+45.15%` Median).
- **Decomposition (`period=7`):** Multiplicative giữ độ lệch chuẩn phần dư ổn định (`0.2170` ở 2023 vs `0.2144` ở 2024, tỷ lệ `0.99x`), tốt hơn Additive (`1.32x`).
- **ACF / PACF:** Chuỗi gốc `ACF(1)=0.4182`, `ACF(7)=0.4221`, `ACF(14)=0.4439`, `ACF(28)=0.3537`; sai phân bậc 1 `ACF(7)=0.1731`, `ACF(14)=0.2373`, `ACF(21)=0.2883`, `ACF(28)=0.1603`.
- **Stationarity:** Chuỗi gốc không dừng quanh hằng số (`ADF p=0.4910`, `KPSS p=0.0100`); sai phân `d=1` và `d=7` dừng mạnh theo cả ADF (`p < 1e-6`) và KPSS (`p >= 0.10`).
- **Outliers:** `17` ngày vượt `1.5 × IQR` (`10` promo-driven spikes, `7` genuine non-promo spikes), giữ nguyên toàn bộ.

---

## 5. Kết quả thực thi Notebook & Unit Tests

- **Notebook 04 (`nbconvert --execute --inplace`):** Thành công (`9/9` code cells chạy không lỗi, ghi file `1,985,943` bytes, sinh đủ `8` PNG trong `reports/eda/`).
- **Unit Tests (`.\.venv\Scripts\python.exe -m unittest discover -s tests -v`):** **`17/17` tests PASSED (`Ran 17 tests in 35.887s — OK`)**, `0` fail, `0` skipped.

---

## 6. Git Status & Data Integrity

- Nhánh: `main...origin/main [ahead 3]` (chưa commit, chưa push, chưa reset/rebase).
- Không có thay đổi trên `data/synthetic/raw/` hoặc `data/synthetic/processed/`, không phát sinh Olist references mới.

---

## 7. Những giới hạn còn tồn tại

1. Chuỗi chỉ dài `2` năm (`2023–2024`), chưa đủ nhiều chu kỳ để khẳng định chắc chắn annual seasonality dài hạn.
2. Phân tích `is_promo_period` chỉ mang tính mô tả lịch sử; chưa mô hình hóa khả năng biết trước lịch khuyến mãi tại forecast origin.
3. Các hàm ý về đặc trưng (`lag`, `rolling`, `calendar`, `time_idx`) và lựa chọn mô hình (`Ridge` vs `RF` vs `XGBoost`) hiện mới ở mức giả thuyết chẩn đoán, cần kiểm chứng thực nghiệm ở **Task 05–06**.

---

## 8. Xác nhận phạm vi Task 04

Xác nhận **chỉ hoàn thành Task 04 — EDA & Time Series Diagnostics**:
- Không tạo lag features hay rolling features đầu vào mô hình.
- Không tạo `supervised_features.csv`.
- Không chia train/val/test hay huấn luyện, tuning, đánh giá mô hình.
- Không chỉnh sửa `daily_delivered_revenue.csv`, `config.json` hay `src/`.
- Không thực hiện Task 05 trở đi và không commit/push Git.
