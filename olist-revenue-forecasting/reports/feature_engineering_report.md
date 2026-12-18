# Báo cáo Feature Engineering & Supervised Dataset — Task 05

**Đề tài:** Nghiên cứu và ứng dụng các mô hình học máy trong dự báo doanh thu thương mại điện tử  
**Notebook nguồn:** [notebooks/05_feature_engineering.ipynb](file:///D:/Filehoc/beehexa/olist-revenue-forecasting/notebooks/05_feature_engineering.ipynb)  
**Module nguồn:** [src/features/build_features.py](file:///D:/Filehoc/beehexa/olist-revenue-forecasting/src/features/build_features.py)

---

## 1. Chiến lược & Kích thước Bộ dữ liệu Học có Giám sát

- **Chiến lược:** Direct Multi-Output Forecasting (`horizon = 14` ngày liên tiếp). Tại mỗi `forecast_origin` $t$, mô hình sử dụng `47` đặc trưng chỉ tính từ dữ liệu lịch sử $\le t$ và thông tin lịch tất định của $[t+1, t+14]$ để dự báo đồng thời $Y_t = [y_{t+1}, \dots, y_{t+14}]$.
- **Tệp kết quả:** `data/synthetic/features/supervised_features.csv` và `feature_metadata.json`.
- **Kích thước:** **`1,785` mẫu × `62` cột** (`1` cột `forecast_origin`, `47` cột feature, `14` cột mục tiêu `target_horizon_01..target_horizon_14`), không có NaN hay giá trị vô hạn.
- **Phạm vi gốc dự báo:** `2021-01-28` đến `2025-12-17` (sau `28` ngày warm-up `2021-01-01..2021-01-28`).

## 2. Năm nhóm đặc trưng (`47` features)

1. **`origin_calendar_features` (14):** `origin_day_of_week`, `origin_day_of_month`, `origin_month`, `origin_quarter`, `origin_week_of_year`, `origin_is_weekend`, `origin_is_month_start/end`, `origin_is_quarter_start/end`, `origin_day_of_week_sin/cos`, `origin_month_sin/cos`.
2. **`future_calendar_features` (7):** thông tin lịch tất định trên cửa sổ $[t+1, t+14]$ (`future_horizon_crosses_month`, `future_horizon_has_month_start/end`, `future_horizon_has_quarter_start/end`, `future_h_end_month_sin/cos`).
3. **`lag_features` (5):** `revenue_lag_1` ($y_t$), `lag_7` ($y_{t-6}$), `lag_14`, `lag_21`, `lag_28`.
4. **`rolling_features` (14):** Mean/Std/Min/Max/CV trên các cửa sổ 7, 14, 28 ngày kết thúc tại $t$.
5. **`trend_momentum_features` (7):** `time_idx`, `rev_pct_change_1d`, `rev_pct_change_7d`, `ma_diff_7_28`, `ma_ratio_7_28`, `momentum_7d`, `momentum_14d`.

## 3. Kiểm soát Rò rỉ Dữ liệu & Purged Temporal Split

- Biến `is_promo_period` **không** đưa vào tập feature.
- `get_purged_train_mask` đảm bảo toàn bộ cửa sổ $[t+1, t+14]$ của mọi mẫu train hoàn tất $\le \text{eval\_origin}$.
- **Validation (`26` folds × 14 ngày):** `2024-01-04 .. 2025-01-01` (`364` ngày, Fold 1 train `1,057` mẫu `2021-01-28..2023-12-20`).
- **Test Holdout (`26` windows × 14 ngày):** `2025-01-02 .. 2025-12-31` (`364` ngày, Window 1 train `1,421` mẫu `2021-01-28..2024-12-18`).
- Toàn bộ kiểm thử rò rỉ trong `tests/test_features_direct.py` đạt 100% (`0` sai khác khi làm nhiễu mục tiêu sau `cutoff_origin`).
