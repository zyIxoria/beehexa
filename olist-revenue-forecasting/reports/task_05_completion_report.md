# Báo cáo Hoàn thành Task 05 — Feature Engineering & Supervised Dataset Construction

> **Ngày hoàn thành:** `2026-12-18`  
> **Dự án:** *Nghiên cứu và ứng dụng các mô hình học máy trong dự báo doanh thu thương mại điện tử* (`D:\Filehoc\beehexa\olist-revenue-forecasting`)  
> **Phạm vi:** Chỉ hoàn thành **Task 05 — Feature Engineering & Supervised Dataset Construction**; chưa thực hiện huấn luyện hay đánh giá mô hình (Task 06).

---

## 1. File đã tạo

- [data/synthetic/features/supervised_features.csv](file:///D:/Filehoc/beehexa/olist-revenue-forecasting/data/synthetic/features/supervised_features.csv) (`472,851` bytes) — `690` mẫu × `62` cột (`forecast_origin`, `47` features, `14` targets).
- [data/synthetic/features/feature_metadata.json](file:///D:/Filehoc/beehexa/olist-revenue-forecasting/data/synthetic/features/feature_metadata.json) (`5,388` bytes) — metadata các nhóm feature, target columns, validation/test folds và ngưỡng purge.
- [tests/test_features_direct.py](file:///D:/Filehoc/beehexa/olist-revenue-forecasting/tests/test_features_direct.py) — `7` test methods kiểm chứng toàn bộ 12 điều kiện alignment, leakage, deterministic future calendar và purge boundary.
- [notebooks/05_feature_engineering.ipynb](file:///D:/Filehoc/beehexa/olist-revenue-forecasting/notebooks/05_feature_engineering.ipynb) (`142,942` bytes) — Notebook 10 phần đã chạy từ đầu đến cuối.
- [reports/feature_engineering/01_train_feature_target_correlation.png](file:///D:/Filehoc/beehexa/olist-revenue-forecasting/reports/feature_engineering/01_train_feature_target_correlation.png) (`108,335` bytes) — biểu đồ tương quan chỉ tính trên phân vùng Train (`origins <= 2024-07-30`).
- [reports/feature_engineering_report.md](file:///D:/Filehoc/beehexa/olist-revenue-forecasting/reports/feature_engineering_report.md) — báo cáo kỹ thuật Feature Engineering.
- [reports/task_05_completion_report.md](file:///D:/Filehoc/beehexa/olist-revenue-forecasting/reports/task_05_completion_report.md) — báo cáo nghiệm thu Task 05 này.

---

## 2. File đã chỉnh sửa

- [src/features/build_features.py](file:///D:/Filehoc/beehexa/olist-revenue-forecasting/src/features/build_features.py) — giữ nguyên các hàm one-step cũ (đảm bảo backward compatibility với 17 unit tests hiện có) và bổ sung đầy đủ pipeline **Direct Multi-Output**: `build_origin_calendar_features`, `build_future_horizon_calendar_features`, `build_direct_lag_features`, `build_direct_rolling_features`, `build_trend_momentum_features`, `build_multioutput_targets`, `get_purged_train_mask`, `build_direct_supervised_dataset`.
- *(Không chỉnh sửa `data/synthetic/raw/*`, `data/synthetic/processed/*`, `config.json`, `src/data/*`, `src/models/train_models.py`.)*

---

## 3. Test đã chạy & Kết quả thực tế

- **Notebook 05 (`nbconvert --execute --inplace`):** Exit code `0`, toàn bộ `9/9` code cells chạy thông suốt không lỗi; `Perturbation Leakage Test` đạt `max_feat_diff = 0.0`.
- **Unit tests (`.\.venv\Scripts\python.exe -m unittest discover -s tests -v`):** **`24/24` tests PASSED (`Ran 24 tests in 20.018s — OK`)**, `0` fail, `0` skipped (`17` tests cũ + `7` test methods leakage/alignment Task 05).
- **Kết quả định lượng thực tế:**
  - Số ngày đầu vào: `731` (`2023-01-01` → `2024-12-31`).
  - Số mẫu supervised hợp lệ: **`690`** (`forecast_origin`: `2023-01-28` → `2024-12-17`).
  - Tổng số features: **`47`** (`14` origin calendar + `7` future calendar + `5` lag + `14` rolling + `7` trend/momentum), `0` NaN, `0` inf.
  - Tổng số targets: **`14`** (`target_horizon_01` .. `target_horizon_14`, kiểu `int64` VND).
  - Các mốc benchmark `Train (2023-01-29..2024-08-13)` / `Val (2024-08-14..2024-10-22)` / `Test (2024-10-23..2024-12-31)` giữ nguyên `100%`, kèm cơ chế `get_purged_train_mask()` (`550`..`606` mẫu cho 5 Validation folds).

---

## 4. Các vấn đề còn tồn tại & Những phần chưa thực hiện

- **Vấn đề cần xử lý khi vào Task 06:** `src/models/train_models.py` hiện đang triển khai `evaluate_config_across_folds` theo kiểu recursive one-step cũ; sang Task 06 sẽ cần bổ sung luồng huấn luyện & đánh giá **Direct Multi-Output** đọc từ `data/synthetic/features/supervised_features.csv` và `get_purged_train_mask()`.
- **Những phần chưa thực hiện (giữ đúng phạm vi Task 05):**
  - Chưa fit scaler, chưa huấn luyện mô hình (`Ridge`, `Random Forest`, `XGBoost`), chưa tuning hyperparameters.
  - Chưa chạy mô hình trên tập Validation hay Test Holdout.
  - Chưa commit/push Git.
