# Kế hoạch Chuyển đổi Dự án sang Dữ liệu Mô phỏng (Phase A — Synthetic Migration Plan)

> **Phạm vi tài liệu:** Kết quả kiểm tra hiện trạng project (`Audit Project`) và lộ trình chuyển đổi thực nghiệm chính của đề tài *"Nghiên cứu và ứng dụng các mô hình học máy trong dự báo doanh thu thương mại điện tử"* từ bộ dữ liệu Olist sang dữ liệu thương mại điện tử mô phỏng có thể tái lập. Tài liệu này chỉ phục vụ lập kế hoạch; **chưa phát sinh dữ liệu và chưa chỉnh sửa các artifact đã hoàn thành**.

---

## 1. Hiện trạng dự án (Current Project Status)

- **Đường dẫn project:** `D:\Filehoc\beehexa\olist-revenue-forecasting`
- **Repository / Nhánh:** `zyIxoria/beehexa` · Nhánh `main` (`## main...origin/main [ahead 3]`, working tree sạch).
- **Lịch sử commit gần nhất:**
  - `ee8f765` — `feat(task-06): implement recursive 14-day expanding-window validation and model selection`
  - `60db952` — `feat(task-05): build leakage-free feature pipeline and supervised dataset`
  - `2c02d69` — `docs(task-04): align PACF CI validation and update README status`
- **Môi trường thực thi:** Python `3.13` tại `.venv`, Jupyter kernel `olist-forecast` (`Python (Olist Forecast)`).
- **Tiến độ các Task trên Olist:**
  - **Task 01–06:** Đã hoàn thành và chạy kiểm chứng đầy đủ (`01_problem_definition.ipynb` → `06_model_training_validation.ipynb`).
  - **Task 07 (Final Test Evaluation & 14-day Forecasting trên Olist):** **Chưa thực hiện** (chưa có notebook `07_*`, chưa có `reports/test/`).

---

## 2. Danh mục các file phụ thuộc Olist hiện tại (Current Olist-Dependent Files)

Các thành phần sau gắn trực tiếp với dữ liệu Olist (`2017-01-05`–`2018-08-21`, `BRL`) và **được bảo toàn nguyên trạng** (không xóa, không ghi đè):

- **Dữ liệu Olist:**
  - `data/raw/*.csv` (`olist_orders_dataset.csv`, `olist_order_items_dataset.csv`, `olist_products_dataset.csv`, `product_category_name_translation.csv`)
  - `data/processed/daily_delivered_revenue.csv` (`594` ngày)
  - `data/features/supervised_features.csv` (`566` dòng × `32` cột)
- **Notebooks Olist:**
  - `notebooks/01_problem_definition.ipynb` → `notebooks/06_model_training_validation.ipynb`
- **Báo cáo & biểu đồ Olist:**
  - `reports/data_profile.md`, `reports/data_cleaning_report.md`, `reports/eda_time_series_report.md`, `reports/feature_engineering_report.md`, `reports/model_training_report.md`
  - `reports/profiling/*`, `reports/eda/*`, `reports/validation/*`
- **Model artifacts Olist:**
  - `models/{ridge,random_forest,xgboost}/{model.joblib,metadata.json}`
- **Cấu hình & tài liệu gốc gắn Olist:**
  - `config.json` (hiện đang chứa `dataset_name`, `dataset_source`, `currency: BRL`, `analysis_start_date`, `analysis_end_date` của Olist)
  - `README.md` (hiện mô tả Olist là dữ liệu thực nghiệm chính)

---

## 3. Các thành phần tái sử dụng được (Reusable Components)

Qua kiểm tra mã nguồn thực tế trong `src/`:

1. **`src/evaluation/metrics.py` — Tái sử dụng 100% nguyên bản:**
   - Các hàm `compute_mae`, `compute_rmse`, `compute_smape`, `compute_all_metrics` độc lập hoàn toàn với nguồn dữ liệu và đơn vị tiền tệ.
2. **`src/features/build_features.py` — Tái sử dụng 100% nguyên bản:**
   - `add_lag_features`, `add_rolling_features`, `add_calendar_features`, `build_supervised_dataset` nhận tham số `input_date_col`, `output_date_col`, `target_col`, `lags`, `windows`, không hardcode Olist hay ngày cụ thể.
3. **`src/forecasting/recursive.py` — Tái sử dụng 100% nguyên bản:**
   - `build_single_step_features`, `recursive_forecast_baseline`, `recursive_forecast_model` chỉ phụ thuộc `history_values`, `forecast_date`, `analysis_start_date`, `feature_columns`.
4. **`src/models/train_models.py` — Tái sử dụng toàn bộ phần huấn luyện & lưới siêu tham số:**
   - `get_param_grid`, `build_estimator` (`Ridge`, `Random Forest`, `XGBoost`), và `evaluate_config_across_folds` hoàn toàn độc lập với Olist.

---

## 4. Các thành phần cần điều chỉnh (Components Requiring Modification)

1. **`src/models/train_models.py`:**
   - `DEFAULT_VALIDATION_FOLDS` hiện đang gắn cứng các mốc ngày của Olist (`2018-04-03` → `2018-06-12`). Cần bổ sung hàm sinh fold động `build_expanding_folds(first_origin, n_folds=5, horizon=14)` (vẫn giữ `DEFAULT_VALIDATION_FOLDS` để bảo toàn khả năng chạy lại của notebook 06 trên Olist).
2. **`config.json` (và lưu trữ cấu hình Olist cũ):**
   - Trước khi cập nhật `config.json` sang cấu hình dữ liệu mô phỏng (nguồn, `dataset_type: "Synthetic"`, khoảng thời gian `24` tháng, đơn vị tiền tệ, `random_seed`, `simulation_assumptions`), sao lưu bản cấu hình Olist hiện tại sang `config_olist.json` (hoặc lưu cấu hình synthetic riêng/cập nhật có cấu trúc rõ ràng) để không mất cấu hình gốc của các notebook Olist 01–06.
3. **`.gitignore`:**
   - Bổ sung các đường dẫn dữ liệu mô phỏng kích thước lớn và artifacts: `data/synthetic/raw/*`, `data/synthetic/processed/*`, `data/synthetic/features/*`, `models/synthetic/*` (không commit CSV dữ liệu thô/lớn vào repository public).
4. **`README.md`:**
   - Cập nhật minh bạch định hướng mới: nghiên cứu độc lập sử dụng dữ liệu mô phỏng được xây dựng với sự hỗ trợ của AI và phát sinh bằng Python tái lập theo random seed; công khai không dùng dữ liệu nội bộ/khách hàng của Beehexa; ghi rõ Olist là giai đoạn thực nghiệm tiền đề đã được bảo lưu.

---

## 5. Các file cần tạo mới (New Files to Create in Phase C)

### 5.1. Module phát sinh dữ liệu
- `src/data/generate_synthetic_data.py` — Phát sinh danh mục sản phẩm, đơn hàng, chi tiết đơn hàng, tổng hợp doanh thu hằng ngày, kiểm tra toàn vẹn dữ liệu và xuất CSV vào `data/synthetic/raw/` và `data/synthetic/processed/`.

### 5.2. Cấu trúc dữ liệu & model artifacts riêng cho Synthetic
- `data/synthetic/raw/` (`synthetic_products.csv`, `synthetic_orders.csv`, `synthetic_order_items.csv`)
- `data/synthetic/processed/daily_delivered_revenue.csv`
- `data/synthetic/features/supervised_features.csv`
- `models/synthetic/{ridge,random_forest,xgboost}/{model.joblib,metadata.json}`

### 5.3. Notebooks, báo cáo và thư mục kết quả riêng
- `notebooks/02_synthetic_data_understanding.ipynb` & `reports/synthetic_data_profile.md` (+ `reports/synthetic/profiling/`)
- `notebooks/03_synthetic_data_cleaning_revenue.ipynb` & `reports/synthetic_data_cleaning_report.md`
- `notebooks/04_synthetic_eda_time_series.ipynb` & `reports/synthetic_eda_time_series_report.md` (+ `reports/synthetic/eda/`)
- `notebooks/05_synthetic_feature_engineering.ipynb` & `reports/synthetic_feature_engineering_report.md`
- `notebooks/06_synthetic_model_training_validation.ipynb` & `reports/synthetic_model_training_report.md` (+ `reports/synthetic/validation/`)
- `notebooks/07_synthetic_final_test_evaluation.ipynb` & `reports/synthetic_final_test_evaluation_report.md` (+ `reports/synthetic/test/`)

---

## 6. Chiến lược chuyển đổi dữ liệu (Data Migration Strategy)

- **Cách ly hoàn toàn không gian lưu trữ (Namespace Isolation):** Mọi dữ liệu, mô hình và báo cáo mới sử dụng tiền tố/thư mục `synthetic` (`data/synthetic/`, `models/synthetic/`, `notebooks/0X_synthetic_*.ipynb`, `reports/synthetic_*`). Không trộn lẫn bản ghi Olist và bản ghi mô phỏng trong cùng một bảng hay cùng một thực nghiệm.
- **Tách bạch kết quả đánh giá:** Không kế thừa các giá trị `MAE`, `RMSE`, `sMAPE` từ Olist (`6,648.60 BRL`, v.v.) sang báo cáo mới; toàn bộ quá trình chẩn đoán EDA, tuning Validation và đánh giá Test được chạy lại hoàn toàn trên dữ liệu mô phỏng.
- **Nhất quán công thức target:** Giữ nguyên bản chất định nghĩa biến mục tiêu `daily_delivered_revenue` là tổng doanh thu hàng hóa thuần (`quantity * unit_price - discount_amount`) của các đơn hàng có `order_status == "delivered"`, gán theo `order_date` (`order_purchase_timestamp`), không cộng phí ship, không phải doanh thu kế toán.

---

## 7. Rủi ro và tiêu chí kiểm soát (Risks & Validation Criteria)

| Rủi ro tiềm ẩn | Biện pháp kiểm soát & Tiêu chí nghiệm thu |
| :--- | :--- |
| Quy luật sinh dữ liệu quá đơn giản khiến ML đạt sai số gần như bằng `0` | Kết hợp nhiễu tự tương quan AR(1), phân phối số đơn quá phân tán (Negative Binomial), độ trễ hiệu ứng khuyến mãi, biến động giỏ hàng ngẫu nhiên và tỷ lệ hủy đơn thay đổi. |
| Rò rỉ biến không quan sát được (`promo_planned` tương lai hoặc `order_count`) | Tập feature trong `supervised_features.csv` chỉ giữ đúng 30 đặc trưng lịch sử + lịch từ `build_features.py`; kiểm tra perturbation invariance như Task 05/06. |
| Nhầm lẫn dữ liệu mô phỏng với dữ liệu thực của Beehexa | Ghi chú minh bạch trong mọi báo cáo, specification và README rằng đây là dữ liệu mô phỏng phục vụ nghiên cứu học thuật với sự hỗ trợ của AI. |
| Hỏng tính tái lập hoặc sai lệch giữa giao dịch và tổng ngày | Cố định `random_seed`, kiểm tra tổng `daily_delivered_revenue` khớp `SUM(quantity * unit_price - discount_amount)` từ `order_items` (`delivered`) với sai số `0`. |
| Vô tình ghi đè hoặc mất cấu hình/kết quả Olist | Sao lưu `config_olist.json`, giữ nguyên toàn bộ file Olist cũ, và kiểm tra `git status`/`git diff` trước khi chuyển bước. |

---

## 8. Thứ tự thực hiện (Execution Order)

1. **Hoàn thành Phase A & Phase B** (`synthetic_migration_plan.md` & `synthetic_data_specification.md`) → **Dừng chờ người dùng xác nhận các giả định**.
2. **Cập nhật hạ tầng cấu hình** (`config_olist.json`, `config.json`, `.gitignore`, hàm sinh fold trong `src/models/train_models.py`, và xây dựng `src/data/generate_synthetic_data.py` kèm unit test tái lập).
3. **Task 02 (Synthetic):** Data Understanding & Profiling → báo cáo và chờ xác nhận.
4. **Task 03 (Synthetic):** Data Cleaning & Revenue Construction → báo cáo và chờ xác nhận.
5. **Task 04 (Synthetic):** EDA & Time Series Diagnostics → báo cáo và chờ xác nhận.
6. **Task 05 (Synthetic):** Feature Engineering & Leakage Verification → báo cáo và chờ xác nhận.
7. **Task 06 (Synthetic):** Model Training & Temporal Validation → báo cáo và chờ xác nhận.
8. **Task 07 (Synthetic):** Final Test Evaluation & 14-day Rolling-Origin Forecasting → báo cáo hoàn tất và cập nhật `README.md`.
