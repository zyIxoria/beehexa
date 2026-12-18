# Báo cáo Hoàn thành Task 03 — Data Cleaning & Revenue Validation (Synthetic-Only)

> **Ngày hoàn thành:** `2026-12-18`  
> **Dự án:** *Nghiên cứu và ứng dụng các mô hình học máy trong dự báo doanh thu thương mại điện tử* (`D:\Filehoc\beehexa\olist-revenue-forecasting`)  
> **Phạm vi:** Chỉ hoàn thành **Task 03 (Data Cleaning & Revenue Validation)**; không thực hiện Task 04 trở đi.

---

## 1. Files Created

- [src/data/validate_synthetic_data.py](file:///D:/Filehoc/beehexa/olist-revenue-forecasting/src/data/validate_synthetic_data.py) — Module validation không làm biến đổi dữ liệu (`get_target_config`, `validate_schema`, `validate_business_rules`, `validate_referential_integrity`, `rebuild_daily_target`, `reconcile_daily_target`, `validate_temporal_integrity`).
- [tests/test_validation.py](file:///D:/Filehoc/beehexa/olist-revenue-forecasting/tests/test_validation.py) — `6` unit test methods dùng fixture nhỏ kiểm chứng đầy đủ các quy tắc Task 03.
- [notebooks/03_data_cleaning_validation.ipynb](file:///D:/Filehoc/beehexa/olist-revenue-forecasting/notebooks/03_data_cleaning_validation.ipynb) — Notebook validation 10 phần gọi trực tiếp từ `src/data/validate_synthetic_data.py`.
- [reports/data_validation_report.md](file:///D:/Filehoc/beehexa/olist-revenue-forecasting/reports/data_validation_report.md) — Báo cáo Data Cleaning & Validation bằng tiếng Việt.
- [reports/task_03_completion_report.md](file:///D:/Filehoc/beehexa/olist-revenue-forecasting/reports/task_03_completion_report.md) — Báo cáo nghiệm thu Task 03 này.

---

## 2. Files Modified

- [config.json](file:///D:/Filehoc/beehexa/olist-revenue-forecasting/config.json) — Bổ sung khối cấu hình `"target"` tập trung (`column`, `date_column`, `aggregation`, `filters` với `order_status == "delivered"` & `payment_status == "paid"`, `revenue_formula`, `include_shipping_fee: false`, `currency: "VND"`, `retrospective: true`) và giữ nguyên các khóa tương thích cấp cao nhất.
- *(Không chỉnh sửa `src/data/generate_synthetic_data.py`, `src/features/build_features.py`, `src/models/train_models.py`, `data/synthetic/raw/*`, `data/synthetic/processed/*`.)*

---

## 3. Dataset Changes

- **Không có thay đổi nào trên dữ liệu (`0` byte đổi).** Toàn bộ 4 CSV tại `data/synthetic/raw/` và `data/synthetic/processed/` giữ nguyên kích thước, nội dung và timestamp gốc từ Phase C.
- Không tạo thêm file bản sao dư thừa `daily_revenue_validated.csv`; xác nhận [daily_delivered_revenue.csv](file:///D:/Filehoc/beehexa/olist-revenue-forecasting/data/synthetic/processed/daily_delivered_revenue.csv) là **canonical validated target dataset**.

---

## 4. Target Definition Được Triển Khai

Triển khai tập trung qua `config.json["target"]` và `rebuild_daily_target()`:
- Bộ lọc kép: `(order_status == "delivered") & (payment_status == "paid")` (`143,239 / 153,702` đơn, `93.19%`; loại `2,647` đơn `paid` nhưng `shipped`/`processing`).
- Công thức: `SUM(quantity * unit_price - discount_amount)` tính ở kiểu số nguyên `int64` VND, không làm tròn trước khi tổng hợp, không cộng phí vận chuyển (`include_shipping_fee = false`).
- Nhóm theo `order_date` trên lịch ngày liên tục `2023-01-01` → `2024-12-31` (`731` ngày).
- Định nghĩa rõ bản chất **hồi cứu (retrospective)** và giả định lịch sử quan sát đầy đủ tại `forecast_origin` (chưa mô phỏng reporting delay).

---

## 5. Validation Results

Toàn bộ kiểm định trong Notebook 03 trên 4 file CSV thực tế đều **PASS 100%**:
- **Schema Validation:** `17/17` checks PASS (`int64` VND/counts, `YYYY-MM-DD`, đúng schema & đồng bộ `config["target"]`).
- **Business Rule Validation:** `20/20` rules PASS (`0` missing, `0` vi phạm miền giá trị).
- **Referential Integrity (PK/FK):** `10/10` checks PASS (`0` trùng PK, `0` orphan FK).
- **Revenue Reconciliation:** `731/731` ngày khớp tuyệt đối — tổng `174,551,663,000` VND, Mean `238,784,764.71` VND, Median `226,382,000.00` VND, `diff_days_count = 0`, `sum_abs_diff_vnd = 0`, `max_abs_diff_vnd = 0`.
- **Temporal Integrity:** PASS (`731/731` ngày liên tục `2023-01-01` → `2024-12-31`, sắp xếp tăng dần, bước `1` ngày, `0` null, `0` âm).

---

## 6. Unit Test Results

Chạy sau khi hoàn thiện code và tests: `.\.venv\Scripts\python.exe -m unittest discover -s tests -v`
- Tổng số tests: **`17` tests** (`11` tests từ `test_synthetic_data.py` + `6` test methods Task 03 từ `test_validation.py`).
- Kết quả thực tế: **`Ran 17 tests in 35.051s — OK`** (sẽ xác nhận lại lần cuối ngay sau khi ghi báo cáo).

---

## 7. Notebook Execution Results

- Chạy: `.\.venv\Scripts\python.exe -m jupyter nbconvert --to notebook --execute --inplace notebooks\03_data_cleaning_validation.ipynb`
- Kết quả: Exit code `0`, toàn bộ `8/8` code cells chạy tuần tự không lỗi, tạo file `52,522` bytes với đầy đủ bảng kiểm định và assertion pass.

---

## 8. Git Status

- Nhánh: `main...origin/main [ahead 3]` (không commit, không push, không sửa Git history).
- Thay đổi thêm ở Task 03: modified `config.json`, `notebooks/03_data_cleaning_validation.ipynb` (được tạo mới thay thế bản Olist đã xóa ở Phase 1); untracked mới `src/data/validate_synthetic_data.py`, `tests/test_validation.py`, `reports/data_validation_report.md`, `reports/task_03_completion_report.md`.
- Không phát sinh tham chiếu Olist mới.

---

## 9. Outstanding Issues

- Các Task tiếp theo (`Task 04` EDA & Time Series Diagnostics, `Task 05` Feature Engineering, `Task 06` Model Training & Validation, `Task 07` Test Evaluation) chưa được thực hiện.
- Giả định không có reporting delay ở lịch sử trước `forecast_origin` cần tiếp tục được ghi chú ở phần giới hạn của các báo cáo sau.

---

## 10. Xác nhận phạm vi Task 03

Xác nhận **chỉ hoàn thành Task 03 — Data Cleaning & Revenue Validation**:
- Không tái sinh hoặc thay đổi dữ liệu Synthetic và random seed.
- Không xóa hoặc winsorize 17 ngày ngoại lai.
- Không thực hiện feature engineering (`lag`, `rolling`, `supervised_features.csv`).
- Không huấn luyện, tuning hay đánh giá mô hình.
- Không tạo Notebook 04 trở đi và không commit/push Git.
