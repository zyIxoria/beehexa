# Báo cáo Hoàn thành Migration Phase 1 — Chuyển đổi Dự án sang Synthetic-Only

> **Ngày hoàn thành:** `2026-12-18`  
> **Đường dẫn dự án:** `D:\Filehoc\beehexa\olist-revenue-forecasting` (Git branch: `main`, commit history giữ nguyên)  
> **Phạm vi:** Chỉ thực hiện **Phase 1** (dọn dẹp Olist artifacts, loại `synthetic_transactions.csv`, làm sạch `src/`, mở rộng `tests/`, cập nhật `requirements.txt`, `README.md` và viết lại `notebooks/01_problem_definition.ipynb`). **Chưa thực hiện Task 02–07** và **chưa commit/push Git**.

---

## 1. Danh sách file và thư mục đã xóa

Toàn bộ dữ liệu, mô hình, notebook, báo cáo và file cấu hình thuộc giai đoạn Olist đã được xóa khỏi working directory (không tạo thư mục `archive/olist/`, giữ nguyên lịch sử trong Git commits cũ):

- **Dữ liệu Olist:**
  - `data/raw/` (`olist_orders_dataset.csv`, `olist_order_items_dataset.csv`, `olist_products_dataset.csv`, `product_category_name_translation.csv`)
  - `data/processed/` (`daily_delivered_revenue.csv` của Olist)
  - `data/features/` (`supervised_features.csv` của Olist)
- **Dữ liệu Synthetic dư thừa:**
  - `data/synthetic/raw/synthetic_transactions.csv`
- **Model artifacts Olist:**
  - `models/ridge/` (`model.joblib`, `metadata.json`)
  - `models/random_forest/` (`model.joblib`, `metadata.json`)
  - `models/xgboost/` (`model.joblib`, `metadata.json`)
- **Notebooks Olist cũ:**
  - `notebooks/01_problem_definition.ipynb` *(bản Olist cũ; đã thay bằng bản Synthetic mới)*
  - `notebooks/02_data_understanding.ipynb`
  - `notebooks/03_data_cleaning_revenue.ipynb`
  - `notebooks/04_eda_time_series_diagnostics.ipynb`
  - `notebooks/05_feature_engineering.ipynb`
  - `notebooks/06_model_training_validation.ipynb`
- **Báo cáo & bảng kết quả Olist:**
  - `reports/data_profile.md`
  - `reports/data_cleaning_report.md`
  - `reports/eda_time_series_report.md`
  - `reports/feature_engineering_report.md`
  - `reports/model_training_report.md`
  - `reports/profiling/` (7 CSV)
  - `reports/eda/` (6 PNG + 3 CSV)
  - `reports/validation/` (6 PNG + 5 CSV)
- **Cấu hình Olist sao lưu:**
  - `config_olist.json`

---

## 2. Danh sách file đã chỉnh sửa

| File | Nội dung chỉnh sửa chính |
| :--- | :--- |
| [src/data/generate_synthetic_data.py](file:///D:/Filehoc/beehexa/olist-revenue-forecasting/src/data/generate_synthetic_data.py) | Ngừng xuất và xóa `build_transactions_view()` (`synthetic_transactions.csv`); bổ sung lọc đồng thời `order_status == "delivered"` và `payment_status == "paid"` trong `aggregate_daily_delivered_revenue()` và `validate_synthetic_dataset()`. Không chạy lại generator trên `data/synthetic/`. |
| [src/features/build_features.py](file:///D:/Filehoc/beehexa/olist-revenue-forecasting/src/features/build_features.py) | Cập nhật docstring thành trung lập dữ liệu (`daily e-commerce revenue`) và đổi giá trị mặc định `output_date_col` từ `"order_purchase_timestamp"` sang `"order_date"`. |
| [src/evaluation/metrics.py](file:///D:/Filehoc/beehexa/olist-revenue-forecasting/src/evaluation/metrics.py) | Bỏ nhắc `(BRL)` trong docstring của module, `compute_mae` và `compute_rmse`; giữ nguyên công thức MAE, RMSE, sMAPE. |
| [src/forecasting/recursive.py](file:///D:/Filehoc/beehexa/olist-revenue-forecasting/src/forecasting/recursive.py) | Cập nhật ví dụ ngày bắt đầu trong docstring `build_single_step_features` từ `2017-01-05` sang `2023-01-01`; giữ nguyên logic chống leakage và recursive forecasting. |
| [src/models/train_models.py](file:///D:/Filehoc/beehexa/olist-revenue-forecasting/src/models/train_models.py) | Xóa `DEFAULT_VALIDATION_FOLDS` của Olist (`2018-04-03` → `2018-06-12`); giữ `build_expanding_folds`, `get_param_grid`, `build_estimator` và `evaluate_config_across_folds`. |
| [tests/test_synthetic_data.py](file:///D:/Filehoc/beehexa/olist-revenue-forecasting/tests/test_synthetic_data.py) | Xóa test phụ thuộc `DEFAULT_VALIDATION_FOLDS` Olist và `synthetic_transactions.csv`; bổ sung test điều kiện kép `delivered` + `paid`, test `build_expanding_folds`, test `build_supervised_dataset` (kèm kiểm tra perturbation không leakage), và test `recursive_forecast_baseline` / `recursive_forecast_model` / `compute_all_metrics`. |
| [requirements.txt](file:///D:/Filehoc/beehexa/olist-revenue-forecasting/requirements.txt) | Bổ sung `scipy>=1.11.0`; giữ nguyên toàn bộ các thư viện hiện có. |
| [README.md](file:///D:/Filehoc/beehexa/olist-revenue-forecasting/README.md) | Viết lại hoàn toàn theo cấu trúc Synthetic-only (14 mục theo yêu cầu), không còn Olist hay số liệu kết quả thực nghiệm chưa chạy. |
| [notebooks/01_problem_definition.ipynb](file:///D:/Filehoc/beehexa/olist-revenue-forecasting/notebooks/01_problem_definition.ipynb) | Viết lại hoàn toàn cho Synthetic-only (NovaCommerce mô phỏng, `VND`, target `delivered` + `paid`, temporal split `563 / 70 / 70`, đọc cấu hình động từ `config.json`) và chạy kiểm chứng thành công. |

*(Lưu ý: `config.json` được giữ nguyên cấu trúc Synthetic đã chốt ở Phase C; không chỉnh sửa dữ liệu trong `data/synthetic/`.)*

---

## 3. Danh sách file mới

- [reports/phase_1_migration_report.md](file:///D:/Filehoc/beehexa/olist-revenue-forecasting/reports/phase_1_migration_report.md) — báo cáo tổng hợp kết quả Phase 1 migration này.
- *(Thư mục trống `data/synthetic/features/` được khởi tạo sẵn để phục vụ Task 05.)*
- *(Các file tạo từ Phase A/B/Audit trước đó vẫn còn tại `reports/`: `synthetic_data_specification.md`, `synthetic_migration_plan.md`, `project_current_state_audit.md`.)*

---

## 4. Cấu trúc project sau migration

```text
olist-revenue-forecasting/
├── .gitignore
├── config.json
├── README.md
├── requirements.txt
├── data/
│   └── synthetic/
│       ├── raw/
│       │   ├── synthetic_products.csv          (4,194 B)
│       │   ├── synthetic_orders.csv            (6,933,145 B)
│       │   └── synthetic_order_items.csv       (13,222,611 B)
│       ├── processed/
│       │   └── daily_delivered_revenue.csv     (21,963 B)
│       └── features/                           (trống, dành cho Task 05)
├── models/                                     (trống, sẵn sàng cho Task 06)
├── notebooks/
│   └── 01_problem_definition.ipynb             (18,253 B, đã chạy kiểm tra)
├── reports/
│   ├── synthetic_data_specification.md
│   ├── synthetic_migration_plan.md             (tài liệu chuyển tiếp)
│   ├── project_current_state_audit.md          (tài liệu kiểm toán chuyển tiếp)
│   └── phase_1_migration_report.md
├── src/
│   ├── data/
│   │   └── generate_synthetic_data.py
│   ├── evaluation/
│   │   └── metrics.py
│   ├── features/
│   │   └── build_features.py
│   ├── forecasting/
│   │   └── recursive.py
│   └── models/
│       └── train_models.py
└── tests/
    └── test_synthetic_data.py
```

---

## 5. Kết quả kiểm tra Synthetic Dataset trước và sau migration

| Bảng / Chỉ tiêu | Trước Phase 1 (Audit) | Sau Phase 1 | Trạng thái |
| :--- | :---: | :---: | :--- |
| `synthetic_products.csv` | `120 × 4` (4,194 B) | `120 × 4` (4,194 B) | **Bảo toàn nguyên vẹn** |
| `synthetic_orders.csv` | `153,702 × 5` (6,933,145 B) | `153,702 × 5` (6,933,145 B) | **Bảo toàn nguyên vẹn** |
| `synthetic_order_items.csv` | `237,262 × 7` (13,222,611 B) | `237,262 × 7` (13,222,611 B) | **Bảo toàn nguyên vẹn** |
| `synthetic_transactions.csv` | `237,262 × 9` (18,942,392 B, 459 trùng) | **Đã xóa** | **Đã loại khỏi pipeline** |
| `daily_delivered_revenue.csv` | `731 × 4` (21,963 B) | `731 × 4` (21,963 B) | **Bảo toàn nguyên vẹn** |
| Tổng `daily_delivered_revenue` | `174,551,663,000` VND | `174,551,663,000` VND | **Khớp tuyệt đối 100%** |

---

## 6. Xác minh Target Definition (`delivered` + `paid`)

Kiểm tra trực tiếp bằng cross-tab giữa `order_status` và `payment_status` trên `data/synthetic/raw/synthetic_orders.csv` (`153,702` dòng):

| `order_status` \ `payment_status` | `failed` | `paid` | `pending` | `refunded` | Tổng |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `canceled` | 2,197 | 0 | 0 | 5,166 | 7,363 |
| `delivered` | **0** | **143,239** | **0** | **0** | **143,239** |
| `processing` | 0 | 1,040 | 172 | 0 | 1,212 |
| `shipped` | 0 | 1,607 | 281 | 0 | 1,888 |
| **Tổng** | **2,197** | **145,886** | **453** | **5,166** | **153,702** |

- **Phát hiện trước khi sửa code:** Trong `generate_synthetic_data.py` trước Phase 1, hàm `_sample_order_statuses()` luôn gán `payment_status == "paid"` cho 100% đơn `delivered`, nhưng hàm `aggregate_daily_delivered_revenue()` và `validate_synthetic_dataset()` mới chỉ viết điều kiện lọc `order_status == "delivered"` mà chưa kiểm tra tường minh `payment_status == "paid"`.
- **Phân tích ảnh hưởng & chênh lệch trên dữ liệu hiện tại:** Vì toàn bộ `143,239` đơn `delivered` đều có `payment_status == "paid"` (tập `delivered` trùng khít 100% với tập `delivered & paid`), **chênh lệch giá trị target trên dữ liệu hiện có bằng `0` đơn hàng và `0` VND**. Toàn bộ `daily_delivered_revenue.csv` (`174,551,663,000` VND, 731 ngày) giữ nguyên hoàn toàn không thay đổi một đồng nào.
- **Cách xử lý đã thực hiện:** Cập nhật cả `aggregate_daily_delivered_revenue()` lẫn `validate_synthetic_dataset()` để bắt buộc lọc đồng thời `order_status == "delivered"` và `payment_status == "paid"`, đồng thời bổ sung unit test `test_target_requires_both_delivered_and_paid` để khóa chặt quy tắc này cho mọi lần sử dụng về sau.

---

## 7. Kết quả Unit Tests

Lệnh chạy trong `.venv`: `.\.venv\Scripts\python.exe -m unittest discover -s tests -v`  
Kết quả: **11/11 tests PASSED (`OK`, 27.121s)**, 0 fail, 0 skipped:

1. `TestDynamicExpandingFolds.test_invalid_fold_arguments` — ok
2. `TestDynamicExpandingFolds.test_synthetic_validation_and_test_folds` — ok
3. `TestFeatureEngineeringAndRecursiveForecasting.test_baselines_and_metrics` — ok
4. `TestFeatureEngineeringAndRecursiveForecasting.test_build_supervised_dataset_synthetic_shape_and_no_leakage` — ok
5. `TestFeatureEngineeringAndRecursiveForecasting.test_single_step_matches_batch_and_recursive_14_days` — ok
6. `TestSyntheticDataGeneration.test_different_seed_changes_output` — ok
7. `TestSyntheticDataGeneration.test_disk_export_roundtrip_excludes_transactions_view` — ok
8. `TestSyntheticDataGeneration.test_key_integrity_and_revenue_reconciliation` — ok
9. `TestSyntheticDataGeneration.test_random_seed_reproducibility` — ok
10. `TestSyntheticDataGeneration.test_schema_and_integer_vnd_constraints` — ok
11. `TestSyntheticDataGeneration.test_target_requires_both_delivered_and_paid` — ok

---

## 8. Kết quả kiểm tra Olist References

Quét regex trên toàn bộ file active (`.py`, `.ipynb`, `.json`, `.md`, `.txt`, `.gitignore`):

- **Active code (`src/`, `tests/`, `config.json`, `requirements.txt`):** **0** tham chiếu dữ liệu, cột (`order_purchase_timestamp`, `freight_value`, `payment_value`), tiền tệ (`BRL`) hoặc mốc ngày Olist (`2017-01-05`..`2018-08-21`, `DEFAULT_VALIDATION_FOLDS`). *(Từ khóa duy nhất khớp chuỗi con `"olist"` trong mã Python là phương thức `.tolist()`.)*
- **Notebooks & README (`notebooks/01_problem_definition.ipynb`, `README.md`):** Không còn nội dung Olist; chỉ còn tên thư mục gốc `olist-revenue-forecasting/` và tên Jupyter kernel `olist-forecast` / `Python (Olist Forecast)` thuộc cấu hình môi trường cục bộ.
- **Tài liệu chuyển tiếp (`reports/project_current_state_audit.md`, `reports/synthetic_migration_plan.md`):** Còn lưu vết Olist để phục vụ đối chiếu chuyển đổi theo quy định Mục III.2 (sẽ tách/xóa sau khi toàn bộ migration hoàn tất).

---

## 9. Git Status sau Migration

- **Branch:** `main...origin/main [ahead 3]` (không thay đổi lịch sử commit: `ee8f765`, `60db952`, `2c02d69`).
- **Modified (`M`):** `.gitignore`, `config.json`, `README.md`, `requirements.txt`, `notebooks/01_problem_definition.ipynb`, `src/evaluation/metrics.py`, `src/features/build_features.py`, `src/forecasting/recursive.py`, `src/models/train_models.py`.
- **Deleted (`D`):** toàn bộ `notebooks/02`–`06`, 5 báo cáo Olist `.md`, `reports/profiling/`, `reports/eda/`, `reports/validation/`.
- **Untracked (`??`):** `reports/project_current_state_audit.md`, `reports/synthetic_data_specification.md`, `reports/synthetic_migration_plan.md`, `reports/phase_1_migration_report.md`, `src/data/`, `tests/`.
- **Ignored:** `.venv/`, toàn bộ `data/synthetic/` và `models/`.

---

## 10. Những vấn đề chưa giải quyết (Open Items cho các bước tiếp theo)

1. **Task 02–07 trên Synthetic chưa triển khai:** Mới hoàn thành Task 01 (`01_problem_definition.ipynb`); các notebook và báo cáo Task 02–07 chưa được tạo.
2. **Tài liệu chuyển tiếp (`synthetic_migration_plan.md`, `project_current_state_audit.md`):** Đang giữ tạm trong `reports/` để đối chiếu và cần quyết định dọn ở cuối quá trình chuyển đổi.
3. **Tên thư mục gốc & Jupyter kernel (`olist-revenue-forecasting` / `olist-forecast`):** Vẫn giữ nguyên ở Phase 1 để tránh phá vỡ đường dẫn workspace và kernelspec đang chạy.
4. **Khai báo `payment_status` trong `config.json`:** `config.json` hiện chỉ có `status_column: "order_status"` và `valid_order_status: ["delivered"]` (không thêm khóa mới vì yêu cầu Phase 1 giữ nguyên cấu hình đã thống nhất); trong Task 03 có thể cân nhắc đọc thêm hoặc giữ nguyên mặc định `payment_status == "paid"` trong code chuẩn.

---

## 11. Xác nhận Notebook 01 đã hoàn thành

- [notebooks/01_problem_definition.ipynb](file:///D:/Filehoc/beehexa/olist-revenue-forecasting/notebooks/01_problem_definition.ipynb) đã được tạo mới theo đúng 14 nội dung yêu cầu, đọc động trực tiếp `config.json` và được thực thi kiểm chứng bằng `nbconvert --execute --inplace` trên kernel `olist-forecast`.
- Cell code kiểm tra cấu hình (`execution_count = 1`) chạy thành công không lỗi, xác nhận `dataset_type = Synthetic`, `currency = VND`, `731` ngày (`2023-01-01 -> 2024-12-31`), tồn tại đủ 4 file Synthetic chuẩn và xác nhận `synthetic_transactions.csv` đã bị loại khỏi `data/synthetic/raw/`.
