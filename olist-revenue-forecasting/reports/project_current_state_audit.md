# Báo cáo Kiểm toán Hiện trạng Dự án Trước Chuyển đổi Synthetic-Only

> **Ngày kiểm toán:** `2026-12-18`  
> **Đường dẫn dự án:** `D:\Filehoc\beehexa\olist-revenue-forecasting` (Git repository: `D:\Filehoc\beehexa`, nhánh `main`)  
> **Đề tài:** *Nghiên cứu và ứng dụng các mô hình học máy trong dự báo doanh thu thương mại điện tử.*  
> **Phạm vi thực hiện:** Chỉ đọc, kiểm kê và phân tích (`read-only`). Không xóa, không di chuyển, không chỉnh sửa mã nguồn/cấu hình, không phát sinh lại dữ liệu, không chạy notebook, không train model và không thao tác Git write.

**Quy ước phân loại độ tin cậy trong báo cáo:**
- **[Đã xác minh]**: Quan sát trực tiếp qua việc đọc file, kiểm tra schema/dữ liệu và kết quả lệnh read-only trong phiên làm việc.
- **[Suy luận]**: Kết luận kỹ thuật hoặc đề xuất kiến trúc được suy ra trực tiếp từ các bằng chứng đã xác minh (ví dụ: dự báo lỗi runtime nếu chạy notebook Olist với `config.json` hiện tại).
- **[Chưa xác minh]**: Chưa chạy kiểm chứng thực nghiệm trực tiếp trong phiên kiểm toán này (ví dụ: chưa thực thi lại các notebook `01`–`06` bằng Jupyter/nbconvert).

---

## 1. Executive Summary

1. **Trạng thái chuyển tiếp dở dang (Hybrid Transition State) [Đã xác minh]:** Dự án hiện đang nằm ở trạng thái giao thời giữa nghiên cứu **Olist (BRL, 2017-01-05 → 2018-08-21, Task 01–06 hoàn thành)** và hệ thống **Synthetic Data (VND, 2023-01-01 → 2024-12-31, hoàn thành hạ tầng + phát sinh dữ liệu Phase C)**.
2. **Mất đồng bộ cấu hình với Notebook cũ [Đã xác minh + Suy luận]:** File `config.json` tại root đã được cập nhật sang cấu hình Synthetic (`date_column: "order_date"`, `currency: "VND"`, bỏ `price_column`), trong khi bản sao Olist đã lưu tại `config_olist.json`. Toàn bộ `notebooks/01`–`06`, `README.md`, dữ liệu `data/raw/`, `data/processed/`, `data/features/`, `models/` và `reports/profiling|eda|validation/` vẫn thuộc về Olist. Nếu chạy `notebooks/01` hoặc `03` ngay lúc này sẽ gặp lỗi do `config.json` đã đổi sang Synthetic.
3. **Chất lượng bộ dữ liệu Synthetic [Đã xác minh]:** Dữ liệu tại `data/synthetic/` hoàn chỉnh (`731` ngày liên tục `2023-01-01` → `2024-12-31`, `153,702` đơn hàng, `237,262` dòng sản phẩm, `120` sản phẩm, `0` null, toàn vẹn PK/FK `100%`, kiểu số nguyên `int64` VND và khớp chính xác tổng `174,551,663,000` VND giữa `daily_delivered_revenue` và `synthetic_order_items`).
4. **Phát hiện quan trọng ở `synthetic_transactions.csv` [Đã xác minh]:** Bảng `synthetic_transactions.csv` là bản join thuần túy từ `synthetic_order_items.csv` + `synthetic_orders.csv` nhưng lại bỏ cột `order_item_seq` và `is_promo_period`, dẫn đến phát sinh **`459` dòng trùng lặp hoàn toàn** và **`1,671` cặp `(order_id, product_id)` trùng lặp** (khi một đơn chọn cùng SKU ở 2 dòng item khác nhau). Bảng này không tham gia tính target và nên được loại khỏi pipeline chính hoặc chỉ giữ làm bảng tham chiếu phụ có ghi chú rõ.
5. **Khả năng tái sử dụng Source Code (`src/`) [Đã xác minh]:** Các module `src/features/build_features.py`, `src/forecasting/recursive.py`, `src/evaluation/metrics.py`, `src/models/train_models.py` có logic toán học hoàn toàn dùng lại được cho Synthetic (`dataset-agnostic`), chỉ cần chỉnh nhẹ các giá trị mặc định/docstring mang nhãn Olist (`BRL`, `2017-01-05`, `order_purchase_timestamp`, `DEFAULT_VALIDATION_FOLDS`) để sạch sẽ hoàn toàn.

---

## 2. Current Project Structure

Kết quả kiểm kê toàn bộ file thực tế trong `D:\Filehoc\beehexa\olist-revenue-forecasting` (không tính nội dung bên trong `.venv/` và `__pycache__/`):

| Thành phần / Đường dẫn | Phân loại | Số file / Kích thước đáng chú ý | Mô tả ngắn |
| :--- | :--- | :--- | :--- |
| `config.json` | **Synthetic** | 1 file (1,646 B) | Cấu hình nghiên cứu đang active (đã chuyển sang Synthetic, VND, 2023–2024) |
| `config_olist.json` | **Olist** | 1 file (769 B) | Bản sao lưu cấu hình Olist (BRL, 2017-01-05 → 2018-08-21) |
| `requirements.txt` | **Dùng chung** | 1 file (361 B) | Khai báo thư viện Python cốt lõi cho toàn pipeline |
| `.gitignore` | **Dùng chung** | 1 file (448 B) | Đã ignore cả `data/` (Olist & Synthetic) và `models/` |
| `README.md` | **Olist** (cần viết lại) | 1 file (8,577 B) | Đang mô tả dự án Olist Task 01–06 |
| `data/raw/` | **Olist** | 4 CSV (~35.48 MB) | Dữ liệu gốc Kaggle Olist |
| `data/processed/` | **Olist** | 1 CSV (16,885 B) | `daily_delivered_revenue.csv` (594 ngày Olist) |
| `data/features/` | **Olist** | 1 CSV (188,144 B) | `supervised_features.csv` (566 dòng × 32 cột Olist) |
| `data/synthetic/raw/` | **Synthetic** | 4 CSV (~39.10 MB) | Bảng giao dịch & sản phẩm mô phỏng (`products`, `orders`, `order_items`, `transactions`) |
| `data/synthetic/processed/` | **Synthetic** | 1 CSV (21,963 B) | `daily_delivered_revenue.csv` (731 ngày Synthetic) |
| `data/synthetic/features/` | **Synthetic** | Trống (chưa tạo) | Dự kiến chứa supervised dataset của Synthetic ở Task 05 |
| `notebooks/` (`01`–`06`) | **Olist** | 6 `.ipynb` (~2.62 MB) | Toàn bộ 6 notebook đã chạy trên dữ liệu Olist |
| `models/` (`ridge`, `random_forest`, `xgboost`) | **Olist** | 6 files (~1.42 MB) | `model.joblib` và `metadata.json` huấn luyện trên Olist |
| `reports/data_profile.md`, `data_cleaning_report.md`, `eda_time_series_report.md`, `feature_engineering_report.md`, `model_training_report.md` | **Olist** | 5 `.md` (~66.8 KB) | Báo cáo kết quả Task 02–06 trên dữ liệu Olist |
| `reports/profiling/` | **Olist** | 7 CSV (~4.7 KB) | Bảng tổng hợp profiling & cleaning của Olist |
| `reports/eda/` | **Olist** | 6 PNG + 3 CSV (~979 KB) | Biểu đồ và bảng kiểm định EDA của Olist |
| `reports/validation/` | **Olist** | 6 PNG + 5 CSV (~1.11 MB) | Kết quả temporal validation của Olist |
| `reports/synthetic_migration_plan.md` | **Synthetic / Chuyển đổi** | 1 `.md` (11,296 B) | Kế hoạch kiểm toán & chuyển đổi Phase A |
| `reports/synthetic_data_specification.md` | **Synthetic** | 1 `.md` (13,485 B) | Đặc tả thiết kế dữ liệu mô phỏng NovaCommerce (Phase B + cập nhật `int64` VND) |
| `src/data/generate_synthetic_data.py` | **Synthetic** | 1 `.py` (30,064 B) | Bộ sinh dữ liệu mô phỏng & kiểm tra tính toàn vẹn |
| `src/features/build_features.py` | **Dùng chung** | 1 `.py` (4,469 B) | Tạo lag, shifted rolling, calendar, `time_idx` chống leakage |
| `src/evaluation/metrics.py` | **Dùng chung** | 1 `.py` (1,823 B) | Tính MAE, RMSE, sMAPE |
| `src/forecasting/recursive.py` | **Dùng chung** | 1 `.py` (5,948 B) | Dự báo cuốn chiếu 14 ngày không rò rỉ dữ liệu tương lai |
| `src/models/train_models.py` | **Dùng chung** | 1 `.py` (7,605 B) | Grid search, estimators, expanding window validation + `build_expanding_folds` |
| `tests/test_synthetic_data.py` | **Synthetic** (+1 test Olist fold) | 1 `.py` (6,347 B) | Unit test cho `generate_synthetic_data` và `build_expanding_folds` |
| `.venv/` | **Dùng chung** | Môi trường Python 3.13 | Virtual environment cục bộ của project |

**Nhận xét về thành phần không rõ mục đích / dư thừa [Đã xác minh]:** Không có file mồ côi vô nghĩa; duy nhất `data/synthetic/raw/synthetic_transactions.csv` là bảng view gộp dư thừa gây trùng dòng (phân tích chi tiết ở Mục 5) và `config_olist.json` chỉ còn ý nghĩa lưu trữ tham chiếu nếu chuyển hẳn sang Synthetic-only.

---

## 3. Olist Artifacts Inventory

Toàn bộ các thành phần sau **[Đã xác minh]** phụ thuộc trực tiếp vào bộ dữ liệu công khai Olist (Kaggle):

### 3.1. Olist Data (`data/raw/`, `data/processed/`, `data/features/`)
| File | Kích thước | Số dòng × cột | Cột & Khoảng ngày thực tế | Phụ thuộc Olist |
| :--- | ---: | ---: | :--- | :--- |
| `data/raw/olist_orders_dataset.csv` | 17,654,914 B | 99,441 × 8 | `order_purchase_timestamp`: `2016-09-04` → `2018-10-17` | **Có** (dữ liệu gốc Olist) |
| `data/raw/olist_order_items_dataset.csv` | 15,438,671 B | 112,650 × 7 | `price`, `freight_value`, `shipping_limit_date` | **Có** (dữ liệu gốc Olist) |
| `data/raw/olist_products_dataset.csv` | 2,379,446 B | 32,951 × 9 | `product_category_name`, kích thước vật lý | **Có** (dữ liệu gốc Olist) |
| `data/raw/product_category_name_translation.csv` | 2,613 B | 71 × 2 | Dịch tên danh mục tiếng Bồ Đào Nha → Anh | **Có** (dữ liệu gốc Olist) |
| `data/processed/daily_delivered_revenue.csv` | 16,885 B | 594 × 4 | `date`: `2017-01-05` → `2018-08-21` (`BRL`) | **Có** (kết quả Task 03 Olist) |
| `data/features/supervised_features.csv` | 188,144 B | 566 × 32 | `order_purchase_timestamp`: `2017-02-02` → `2018-08-21` | **Có** (kết quả Task 05 Olist) |

*(Không tồn tại file `.parquet` hay `.pickle` nào trong `data/`.)*

### 3.2. Olist Notebooks (`notebooks/`)
Tất cả 6 notebook đều có `execution_count` đầy đủ trên kernel `olist-forecast`, đọc dữ liệu Olist và sinh artifact Olist:
- `01_problem_definition.ipynb` (21,312 B, 11 cells): xác định bài toán Olist, kiểm tra `config.json` với assert cứng `order_purchase_timestamp` và `price`.
- `02_data_understanding.ipynb` (344,826 B, 19 cells): đọc 4 CSV trong `data/raw/`, xuất 5 CSV vào `reports/profiling/`.
- `03_data_cleaning_revenue.ipynb` (405,109 B, 21 cells): đọc `olist_orders_dataset.csv` & `olist_order_items_dataset.csv`, xuất `data/processed/daily_delivered_revenue.csv` + 2 CSV trong `reports/profiling/`.
- `04_eda_time_series_diagnostics.ipynb` (865,147 B, 16 cells): đọc `data/processed/daily_delivered_revenue.csv` & 2 CSV Olist gốc (cho Sensitivity A vs B), xuất 6 PNG + 3 CSV vào `reports/eda/`.
- `05_feature_engineering.ipynb` (80,418 B, 17 cells): import `src.features.build_features`, đọc `data/processed/daily_delivered_revenue.csv`, xuất `data/features/supervised_features.csv`.
- `06_model_training_validation.ipynb` (901,394 B, 12 cells): import `src.evaluation.metrics`, `src.forecasting.recursive`, `src.models.train_models` (`DEFAULT_VALIDATION_FOLDS`), xuất 5 CSV + 6 PNG vào `reports/validation/` và lưu model vào `models/{ridge,random_forest,xgboost}/`.

### 3.3. Olist Models (`models/`)
| Thư mục / File | Nội dung đã xác minh | Phụ thuộc Olist |
| :--- | :--- | :--- |
| `models/ridge/model.joblib` (2,778 B) & `metadata.json` (1,043 B) | `Ridge(alpha=0.1)`, train `2017-02-02` → `2018-06-12` (496 dòng), `val_MAE_mean=6648.6044`, `val_RMSE_mean=7964.9975`, `val_sMAPE_mean=21.4391` | **Có** (trọng số & kết quả BRL Olist) |
| `models/random_forest/model.joblib` (1,163,313 B) & `metadata.json` (1,131 B) | `RF(n_estimators=200, max_depth=5, min_samples_leaf=4)`, `val_MAE_mean=8325.8059`, `val_RMSE_mean=9751.3875`, `val_sMAPE_mean=26.8334` | **Có** (trọng số & kết quả BRL Olist) |
| `models/xgboost/model.joblib` (256,878 B) & `metadata.json` (1,177 B) | `XGB(n_estimators=100, max_depth=5, lr=0.03)`, `val_MAE_mean=8130.633`, `val_RMSE_mean=9545.4228`, `val_sMAPE_mean=26.5486` | **Có** (trọng số & kết quả BRL Olist) |

*(Ngoài `metadata.json`, các metrics chi tiết và predictions nằm ở `reports/validation/{fold_metrics,grid_search_results,model_comparison,validation_metrics,validation_predictions}.csv`.)*

### 3.4. Olist Reports (`reports/`)
- **5 báo cáo Markdown Olist:** `data_profile.md` (10,799 B), `data_cleaning_report.md` (9,092 B), `eda_time_series_report.md` (22,257 B), `feature_engineering_report.md` (9,764 B), `model_training_report.md` (14,940 B) — toàn bộ trình bày số liệu Olist (`594` ngày, `BRL`, `13,105,072.33 BRL`).
- **`reports/profiling/` (7 CSV):** `table_overview.csv`, `missing_values.csv`, `duplicate_summary.csv`, `order_status_distribution.csv`, `key_integrity.csv`, `monthly_revenue_summary.csv`, `data_cleaning_summary.csv`.
- **`reports/eda/` (6 PNG + 3 CSV):** `01_trend_daily_rolling.png` .. `06_sensitivity_tail_A_vs_B.png`, `monthly_trend_summary.csv`, `weekday_hac_comparison.csv`, `sensitivity_A_vs_B.csv`.
- **`reports/validation/` (6 PNG + 5 CSV):** `01_model_comparison_mae.png` .. `06_fold_performance.png`, `fold_metrics.csv`, `grid_search_results.csv`, `model_comparison.csv`, `validation_metrics.csv`, `validation_predictions.csv`.

---

## 4. Synthetic Dataset Inventory

Kiểm tra trực tiếp các file đang tồn tại trong `data/synthetic/` bằng Python (không phát sinh lại dữ liệu):

### 4.1. Danh sách file, kích thước, schema và kiểu dữ liệu **[Đã xác minh]**
| File | Kích thước | Số dòng × cột | Cột & `dtype` | Nulls | Full Dups |
| :--- | ---: | ---: | :--- | ---: | ---: |
| `data/synthetic/raw/synthetic_products.csv` | 4,194 B | 120 × 4 | `product_id` (`str`), `category` (`str`), `unit_price` (`int64`), `is_premium` (`int64`) | 0 | 0 |
| `data/synthetic/raw/synthetic_orders.csv` | 6,933,145 B | 153,702 × 5 | `order_id` (`str`), `order_date` (`str`), `order_status` (`str`), `payment_status` (`str`), `is_promo_period` (`int64`) | 0 | 0 |
| `data/synthetic/raw/synthetic_order_items.csv` | 13,222,611 B | 237,262 × 7 | `order_id` (`str`), `order_item_seq` (`int64`), `product_id` (`str`), `category` (`str`), `quantity` (`int64`), `unit_price` (`int64`), `discount_amount` (`int64`) | 0 | 0 |
| `data/synthetic/raw/synthetic_transactions.csv` | 18,942,392 B | 237,262 × 9 | `order_id` (`str`), `order_date` (`str`), `product_id` (`str`), `category` (`str`), `quantity` (`int64`), `unit_price` (`int64`), `discount_amount` (`int64`), `order_status` (`str`), `payment_status` (`str`) | 0 | **459** |
| `data/synthetic/processed/daily_delivered_revenue.csv` | 21,963 B | 731 × 4 | `date` (`str`), `daily_delivered_revenue` (`int64`), `daily_order_count` (`int64`), `daily_item_count` (`int64`) | 0 | 0 |

### 4.2. Kiểm tra toàn vẹn khóa, ràng buộc nghiệp vụ và đối chiếu Phase C **[Đã xác minh]**
- **Khóa chính (PK):** `synthetic_products.product_id`, `synthetic_orders.order_id`, `(order_id, order_item_seq)` trong `synthetic_order_items`, và `daily_delivered_revenue.date` đều duy nhất **100%**.
- **Khóa ngoại (FK):** `order_items.order_id -> orders.order_id` khớp **100%**; `order_items.product_id -> products.product_id` khớp **100%**.
- **Khoảng thời gian liên tục:** `2023-01-01` → `2024-12-31`, đúng **`731` ngày** duy nhất liên tục không có ngày bị thiếu và **`0` ngày** có doanh thu bằng `0`.
- **Ràng buộc nghiệp vụ số nguyên VND:** `quantity >= 1`, `unit_price > 0`, `0 <= discount_amount < quantity * unit_price` đều đạt `True` trên toàn bộ `237,262` dòng.
- **Đối khớp target `daily_delivered_revenue`:** Tổng `(quantity * unit_price - discount_amount)` của các dòng thuộc đơn `order_status == "delivered"` bằng chính xác **`174,551,663,000` VND**, khớp tuyệt đối từng đồng (`exact match: True`) với tổng cột `daily_delivered_revenue`.
- **Đối chiếu số liệu báo cáo Phase C:** Khớp **100%** (`731` ngày, `153,702` orders, `237,262` order items, `120` products, mean `238,784,764.71` VND/ngày ≈ `238.8` triệu VND, seed `42` trong `config.json`, `7/7` unit tests đã pass ở cuối Phase C).

---

## 5. Synthetic Transactions Analysis (`synthetic_transactions.csv`)

### 5.1. Cấu trúc và quan hệ dữ liệu **[Đã xác minh]**
- **Danh sách 9 cột:** `order_id`, `order_date`, `product_id`, `category`, `quantity`, `unit_price`, `discount_amount`, `order_status`, `payment_status`.
- **Mức chi tiết (Grain):** Một dòng trong `synthetic_transactions.csv` đại diện cho một **dòng sản phẩm trong đơn hàng** (thu được bằng cách `inner join` bảng `synthetic_order_items.csv` với 4 cột của `synthetic_orders.csv` trên khóa `order_id`).
- **Kiểm chứng tái tạo:** `order_items.merge(orders[["order_id", "order_date", "order_status", "payment_status"]], on="order_id")` cho kết quả **`equals() == True` tuyệt đối** so với `synthetic_transactions.csv`.
- **Những cột bị mất khi xuất sang bảng gộp:** thiếu `order_item_seq` (từ `order_items`) và thiếu `is_promo_period` (từ `orders`).

### 5.2. Vấn đề trùng lặp và vai trò với target **[Đã xác minh]**
- **Có trùng lặp dữ liệu:** Có **`459` dòng trùng lặp hoàn toàn** (`duplicated().sum() == 459`) và **`1,671` cặp `(order_id, product_id)` bị trùng**.
  - *Nguyên nhân kỹ thuật:* Khi mô phỏng nhiều dòng item trong cùng một đơn hàng (`_simulate_orders_and_items`), hàm chọn ngẫu nhiên SKU có hoàn lại (`rng.choice` với xác suất `sku_weights_by_cat`), nên một đơn hàng có thể xuất hiện cùng `product_id` ở hai dòng `order_item_seq` khác nhau. Trong `synthetic_order_items.csv`, hai dòng này phân biệt rõ nhờ khóa tổ hợp `(order_id, order_item_seq)`. Khi tạo `synthetic_transactions.csv` lại lược bỏ `order_item_seq`, khiến những dòng có cùng `order_id`, `product_id`, `quantity` và `discount_amount` trở thành **bản ghi trùng lặp hoàn toàn**.
- **Có tham gia tính target không?** **Không.** Hàm `aggregate_daily_delivered_revenue` chỉ dùng trực tiếp `synthetic_orders.csv` và `synthetic_order_items.csv`.
- **Có cần thiết cho bài toán dự báo không?** **Không.** Bảng này chiếm tới `18.94 MB` (lớn nhất trong `data/synthetic/raw/`) chỉ để lưu một bản join phi chuẩn hóa gây hiểu nhầm ở bước profiling duplicate (Task 02).

### 5.3. Khuyến nghị
- **Khuyến nghị [Suy luận]: Loại bỏ khỏi tập input chuẩn (hoặc chuyển thành bảng tham chiếu phụ không dùng trong Task 02–03)**. Nếu vẫn muốn xuất `synthetic_transactions.csv` để tiện đối chiếu trực quan 9 cột như specification, cần lưu ý rõ trong Task 02 rằng đây là view phi chuẩn hóa không có khóa dòng (`order_item_seq`), hoặc tốt hơn là bỏ xuất bảng dư thừa này trong pipeline chính và giữ kiến trúc 3 bảng chuẩn hóa (`products`, `orders`, `order_items`) tương tự cấu trúc đa bảng của Olist.

---

## 6. Source Code Dependency Analysis

| File | Chức năng | Phụ thuộc Olist | Dùng được cho Synthetic | Hành động đề xuất |
| :--- | :--- | :--- | :--- | :--- |
| [generate_synthetic_data.py](file:///D:/Filehoc/beehexa/olist-revenue-forecasting/src/data/generate_synthetic_data.py) | Sinh danh mục, đơn hàng, order items, daily revenue và kiểm tra toàn vẹn | **Không** *(chuỗi `"olist"` duy nhất tìm thấy là nằm trong tên hàm `.tolist()`)*. | **Có** (tạo trực tiếp cho Synthetic) | **Giữ nguyên** *(tùy chọn sau này: cân nhắc bỏ xuất `synthetic_transactions.csv` nếu chốt kiến trúc 3 bảng sạch)*. |
| [build_features.py](file:///D:/Filehoc/beehexa/olist-revenue-forecasting/src/features/build_features.py) | Tạo lag (`1,2,3,7,14,21,28`), shifted rolling (`7,14,28`), calendar, `time_idx` | **Nhẹ (chỉ tên mặc định & docstring)**: docstring ghi `"for Olist daily revenue"`; tham số mặc định `output_date_col: str = "order_purchase_timestamp"`. Logic hoàn toàn `dataset-agnostic`. | **Có** (truyền `output_date_col=config["date_column"]` là chạy ngay) | **Chỉnh sửa nhẹ**: cập nhật docstring sang chung/Synthetic và đặt `output_date_col: str = "date"` hoặc `"order_date"` làm mặc định an toàn. |
| [metrics.py](file:///D:/Filehoc/beehexa/olist-revenue-forecasting/src/evaluation/metrics.py) | Tính `MAE`, `RMSE`, `sMAPE` | **Không (chỉ docstring)**: 3 docstring dòng 1, 10, 19 ghi `(BRL)`. Công thức toán học độc lập đơn vị tiền tệ. | **Có** | **Chỉnh sửa nhẹ**: đổi `(BRL)` trong docstring thành `(currency units)` / `(VND)`. |
| [recursive.py](file:///D:/Filehoc/beehexa/olist-revenue-forecasting/src/forecasting/recursive.py) | Xây feature từng bước (`build_single_step_features`) & dự báo cuốn chiếu (`Naive`, `Seasonal Naive`, ML) | **Không (chỉ docstring)**: dòng 31 ghi ví dụ `(2017-01-05)`. Hàm nhận `analysis_start_date` động qua tham số. | **Có** | **Chỉnh sửa nhẹ**: cập nhật ví dụ trong docstring từ `2017-01-05` sang `2023-01-01` (hoặc mô tả tổng quát). |
| [train_models.py](file:///D:/Filehoc/beehexa/olist-revenue-forecasting/src/models/train_models.py) | Grid search, tạo estimator (Ridge/RF/XGB), `build_expanding_folds`, `evaluate_config_across_folds` | **Có biến legacy không active**: giữ `DEFAULT_VALIDATION_FOLDS` của Olist (`2018-04-03` → `2018-06-12`). Hàm `evaluate_config_across_folds` hoàn toàn động (`daily_df["date"]`, `supervised_df[date_col]`, `folds`, `analysis_start_date`). | **Có** (dùng `build_expanding_folds`) | **Chỉnh sửa nhẹ**: xóa hoặc đánh dấu rõ `LEGACY_OLIST_VALIDATION_FOLDS` khi hoàn tất chuyển đổi Synthetic-only. |
| [test_synthetic_data.py](file:///D:/Filehoc/beehexa/olist-revenue-forecasting/tests/test_synthetic_data.py) | Unit tests kiểm tra seed, schema VND, PK/FK, đối khớp doanh thu, `build_expanding_folds` | **Có 1 test tham chiếu Olist**: `test_matches_olist_default_folds` kiểm chứng `build_expanding_folds` với `DEFAULT_VALIDATION_FOLDS` (`2018-04-03`). | **Có** | **Chỉnh sửa nhẹ** (nếu bỏ `DEFAULT_VALIDATION_FOLDS` trong `train_models.py` thì bỏ/cập nhật test tương ứng). |

---

## 7. Configuration and Dependency Audit

### 7.1. Cấu hình (`config.json`, `config_olist.json`, `.gitignore`) **[Đã xác minh]**
- **`config.json` (active):** Đã phản ánh 100% dự án Synthetic (`dataset_type: "Synthetic"`, `currency: "VND"`, `date_column: "order_date"`, `analysis_start_date: "2023-01-01"`, `analysis_end_date: "2024-12-31"`, `random_seed: 42`, `data_paths`, `simulation_assumptions`). Không còn trường `price_column`.
- **`config_olist.json` (backup):** Lưu nguyên trạng cấu hình Olist (`BRL`, `order_purchase_timestamp`, `price_column: "price"`, `2017-01-05` → `2018-08-21`). Hiện không có script nào trong `src/` hay `notebooks/` đọc file này.
- **Sự cố tương thích hiện hữu [Đã xác minh + Suy luận]:**
  - Cả 6 notebook (`01`–`06`) vẫn đọc `../config.json` nhưng:
    1. `01_problem_definition.ipynb` assert `date_column == 'order_purchase_timestamp'` và `price_column == 'price'` → **chắc chắn fail** nếu chạy với `config.json` hiện tại.
    2. `03_data_cleaning_revenue.ipynb` truy cập `CONFIG["price_column"]` → **chắc chắn gặp `KeyError`** với `config.json` hiện tại.
    3. `02`–`06` hardcode đường dẫn Olist (`data/raw`, `data/processed`, `data/features`, `models/`) thay vì đọc `CONFIG["data_paths"]`.
- **`.gitignore`:** Đã cấu hình chuẩn xác, loại trừ `.venv/`, `data/raw/*`, `data/processed/*`, `data/features/*`, `data/synthetic/raw/*`, `data/synthetic/processed/*`, `data/synthetic/features/*`, `models/*`, `models/synthetic/*`.

### 7.2. Dependencies (`requirements.txt` & `.venv`) **[Đã xác minh]**
- **Tất cả thư viện trong `requirements.txt` đã được cài đặt đầy đủ trong `.venv`:** `pandas 3.1.2`, `numpy 2.5.5`, `matplotlib 3.11.2`, `seaborn 0.13.2`, `scikit-learn 1.10.0`, `xgboost 3.4.1`, `statsmodels 0.15.0`, `joblib 1.6.0`, `jupyter 1.1.1`, `ipykernel 7.4.0`, `streamlit 1.68.0`.
- **Không có thư viện nào chỉ dành riêng cho Olist** (không dùng `kaggle`, không dùng package riêng cho dữ liệu Brazil).
- **Thiếu sót nhỏ:** `scipy` (`1.18.1` đã có sẵn trong `.venv` như dependency phụ của sklearn/statsmodels) được dùng trực tiếp ở phân tích thống kê EDA nhưng chưa ghi tường minh trong `requirements.txt`. `pytest` chưa cài trong `.venv` (hiện tại `tests/test_synthetic_data.py` dùng `unittest` chuẩn của Python nên chạy bình thường).
- **Jupyter kernel:** Kernel `olist-forecast` đang đăng ký tại `C:\Users\ADMIN\AppData\Roaming\jupyter\kernels\olist-forecast`, mang tên gọi gắn với Olist nhưng thực chất trỏ vào môi trường Python của dự án (có thể giữ nguyên để tránh vỡ kernelspec hoặc đăng ký thêm tên trung lập hơn nếu muốn).

---

## 8. Notebook Audit

Tất cả 6 notebook hiện tại đều đang `executed = 100%` (dựa trên trạng thái Olist trước khi đổi `config.json`) và dùng kernel `olist-forecast`:

| Notebook | Cells (MD/Code) | Đã chạy | Dữ liệu đọc | Module `src` import | Artifacts tạo ra | Tương thích với Synthetic `config.json` |
| :--- | :---: | :---: | :--- | :--- | :--- | :--- |
| `01_problem_definition.ipynb` | 11 (10/1) | 1/1 | `config.json` | Không | Không | **Lỗi Assert** (yêu cầu `order_purchase_timestamp`, `price`) |
| `02_data_understanding.ipynb` | 19 (10/9) | 9/9 | `config.json`, 4 CSV Olist ở `data/raw/` | Không | 5 CSV ở `reports/profiling/` | **Không tương thích** (hardcode tên file & cột Olist) |
| `03_data_cleaning_revenue.ipynb` | 21 (11/10) | 10/10 | `config.json`, `olist_orders`, `olist_order_items` | Không | `data/processed/daily_delivered_revenue.csv`, 2 CSV `reports/profiling/` | **Lỗi `KeyError: 'price_column'`** + hardcode Olist |
| `04_eda_time_series_diagnostics.ipynb` | 16 (9/7) | 7/7 | `config.json`, `data/processed/...`, 2 CSV Olist gốc | Không | 6 PNG + 3 CSV ở `reports/eda/` | **Không tương thích** (đọc `data/processed/` & làm Sensitivity A/B trên Olist) |
| `05_feature_engineering.ipynb` | 17 (10/7) | 7/7 | `config.json`, `data/processed/daily_delivered_revenue.csv` | `src.features.build_features` | `data/features/supervised_features.csv` | **Không tương thích đường dẫn** (hardcode `data/processed/` & `data/features/`) |
| `06_model_training_validation.ipynb` | 12 (6/6) | 6/6 | `config.json`, `data/processed/...`, `data/features/...` | `src.evaluation.metrics`, `src.forecasting.recursive`, `src.models.train_models` | `models/*`, 5 CSV + 6 PNG ở `reports/validation/` | **Không tương thích** (hardcode path Olist & import `DEFAULT_VALIDATION_FOLDS`) |

*(Trạng thái chạy thực tế đối với `config.json` mới được ghi nhận là **[Suy luận]** dựa trên đọc mã nguồn cell, vì chỉ thị kiểm toán cấm chạy lại notebook.)*

---

## 9. Git Status

Kết quả các lệnh kiểm tra Git trực tiếp tại `D:\Filehoc\beehexa\olist-revenue-forecasting`:

- **Nhánh hiện tại (`git branch --show-current`):** `main`
- **Trạng thái đối chiếu remote (`git status -sb`):** `## main...origin/main [ahead 3]`
- **5 commit gần nhất (`git log -5 --oneline`):**
  1. `ee8f765` — `feat(task-06): implement recursive 14-day expanding-window validation and model selection`
  2. `60db952` — `feat(task-05): build leakage-free feature pipeline and supervised dataset`
  3. `2c02d69` — `docs(task-04): align PACF CI validation and update README status`
  4. `cfdc7f2` — `refactor(task-04): refine HAC piecewise trend, Holm correction, and ACF/PACF CI diagnostics`
  5. `588d114` — `feat(task-04): add EDA and time series diagnostics notebook and report`
- **Thay đổi trên file đã tracked (`git diff --name-status` & `--stat`):**
  - `M olist-revenue-forecasting/.gitignore` (`+4`)
  - `M olist-revenue-forecasting/config.json` (`+33/-9`)
  - `M olist-revenue-forecasting/src/models/train_models.py` (`+28`)
- **File chưa track (`untracked`, chưa commit):**
  - `config_olist.json`
  - `reports/synthetic_data_specification.md`
  - `reports/synthetic_migration_plan.md`
  - `src/data/` (`generate_synthetic_data.py`)
  - `tests/` (`test_synthetic_data.py`)
  - *(Và file `reports/project_current_state_audit.md` được tạo mới ở bước kiểm toán này.)*
- **File bị ignore (`git status --ignored -s`):**
  - `.venv/`
  - `data/` (gồm cả Olist `raw/`, `processed/`, `features/` và Synthetic `synthetic/raw/`, `synthetic/processed/`)
  - `models/` (gồm `ridge/`, `random_forest/`, `xgboost/`)
  - Các thư mục `__pycache__/` trong `src/*/` và `tests/`

---

## 10. Remaining Olist References

Tổng hợp kết quả quét toàn bộ file văn bản/mã nguồn đang active (`.py`, `.ipynb`, `.json`, `.md`, `.txt`, `.gitignore`):

| Nhóm phân loại | File liên quan | Chi tiết tham chiếu & ngữ cảnh thực tế |
| :--- | :--- | :--- |
| **1. Active runtime dependency** | **Không còn** trong `src/data/generate_synthetic_data.py` và `config.json` | Tuy nhiên `src/features/build_features.py` dòng 71 đặt default `output_date_col="order_purchase_timestamp"` và `src/models/train_models.py` chứa `DEFAULT_VALIDATION_FOLDS` (`2018-04-03` → `2018-06-12`). |
| **2. Notebook dependency** | `notebooks/01`–`06` | Tham chiếu trực tiếp `olist_orders_dataset.csv`, `olist_order_items_dataset.csv`, `olist_products_dataset.csv`, `product_category_name_translation.csv`, `BRL`, `data/raw|processed|features/`, `2017-01-05`..`2018-08-21`, `DEFAULT_VALIDATION_FOLDS`. |
| **3. Documentation only** | `README.md`, `reports/data_profile.md`, `reports/data_cleaning_report.md`, `reports/eda_time_series_report.md`, `reports/feature_engineering_report.md`, `reports/model_training_report.md`, `reports/synthetic_migration_plan.md`, docstring trong `metrics.py` (`BRL`), `build_features.py` (`Olist`), `recursive.py` (`2017-01-05`) | Chỉ nằm trong văn bản mô tả hoặc docstring; riêng `reports/synthetic_migration_plan.md` có nhắc đến Olist để giải thích lộ trình chuyển đổi. |
| **4. Historical Git reference** | Lịch sử commit `ee8f765`, `60db952`, `2c02d69`, `cfdc7f2`, `588d114`... và `config_olist.json`, các CSV/PNG Olist trong `reports/{profiling,eda,validation}/`, `models/{ridge,random_forest,xgboost}/`, `data/{raw,processed,features}/` | Là lịch sử và artifact đã tạo của giai đoạn Olist; sẽ được lưu trữ tách biệt hoặc xóa bỏ tùy quyết định cấu trúc Synthetic-only. |
| **5. Unused code / False positive** | `src/data/generate_synthetic_data.py` (dòng 619), `tests/test_synthetic_data.py` (dòng 131–134) | **Lưu ý false positive:** chuỗi `"olist"` trong `generate_synthetic_data.py` thực chất là chữ con trong phương thức `.tolist()`. Trong `tests/test_synthetic_data.py` có 1 test kiểm tra `build_expanding_folds` khớp `DEFAULT_VALIDATION_FOLDS` của `train_models.py`. |

---

## 11. Proposed Synthetic-only Structure

Mục tiêu sau khi người dùng phê duyệt chuyển đổi hoàn toàn là một project thống nhất, sạch sẽ, không trộn lẫn kết quả/dữ liệu Olist với Synthetic:

```text
olist-revenue-forecasting/          # Có thể giữ tên thư mục gốc repository hoặc đổi ở cấp repo sau
├── config.json                     # Cấu hình Synthetic (active duy nhất)
├── requirements.txt                # Bổ sung scipy>=1.11.0 cho đầy đủ thực tế
├── README.md                       # Viết lại cho Synthetic E-Commerce Revenue Forecasting
├── .gitignore                      # Chỉ giữ rule sạch cho Synthetic data & models
├── data/
│   ├── raw/                        # Đưa dữ liệu Synthetic raw về chuẩn (hoặc giữ data/synthetic/raw/)
│   │   ├── synthetic_products.csv
│   │   ├── synthetic_orders.csv
│   │   └── synthetic_order_items.csv
│   ├── processed/
│   │   └── daily_delivered_revenue.csv
│   └── features/
│       └── supervised_features.csv
├── notebooks/
│   ├── 01_problem_definition.ipynb
│   ├── 02_data_understanding.ipynb
│   ├── 03_data_cleaning_revenue.ipynb
│   ├── 04_eda_time_series_diagnostics.ipynb
│   ├── 05_feature_engineering.ipynb
│   ├── 06_model_training_validation.ipynb
│   └── 07_test_evaluation_forecasting.ipynb
├── src/
│   ├── data/
│   │   └── generate_synthetic_data.py
│   ├── features/
│   │   └── build_features.py
│   ├── models/
│   │   └── train_models.py
│   ├── evaluation/
│   │   └── metrics.py
│   └── forecasting/
│       └── recursive.py
├── models/                         # Chỉ lưu các model huấn luyện trên Synthetic
│   ├── ridge/
│   ├── random_forest/
│   └── xgboost/
├── reports/
│   ├── synthetic_data_specification.md
│   ├── synthetic_migration_plan.md
│   ├── project_current_state_audit.md
│   ├── data_profile.md             # Sinh mới hoàn toàn từ Synthetic Task 02
│   ├── data_cleaning_report.md     # Sinh mới hoàn toàn từ Synthetic Task 03
│   ├── eda_time_series_report.md   # Sinh mới hoàn toàn từ Synthetic Task 04
│   ├── feature_engineering_report.md # Sinh mới hoàn toàn từ Synthetic Task 05
│   ├── model_training_report.md    # Sinh mới hoàn toàn từ Synthetic Task 06
│   ├── test_evaluation_report.md   # Sinh mới từ Synthetic Task 07
│   ├── profiling/
│   ├── eda/
│   ├── validation/
│   └── test/
└── tests/
    └── test_synthetic_data.py
```

*Ghi chú lựa chọn cấu trúc đường dẫn dữ liệu [Suy luận]:*
- **Phương án A (Khuyến nghị cho Synthetic-only sạch hoàn toàn):** Lưu dữ liệu Synthetic trực tiếp vào `data/synthetic/...` (như `config.json` hiện tại đã khai báo `data_paths`) nếu muốn giữ lại lịch sử hoặc tránh nhầm lẫn tên thư mục, **HOẶC** chuẩn hóa về `data/raw/`, `data/processed/`, `data/features/` sau khi dọn sạch toàn bộ artifact Olist (hoặc đưa artifact Olist cũ vào một thư mục lưu trữ `archive/olist/` bên ngoài luồng chính hoặc chỉ giữ trong Git history). Cần thống nhất lựa chọn giữa `data/synthetic/...` và `data/...` trước khi sửa `notebooks/` để tránh đổi đường dẫn nhiều lần.

---

## 12. File-by-file Migration Plan (Đề xuất — Chưa thực hiện)

| Đường dẫn hiện tại | Hành động đề xuất | Lý do |
| :--- | :--- | :--- |
| `config.json` | **Giữ nguyên** (hoặc cập nhật `data_paths` nếu gộp về `data/`) | Đã đúng chuẩn Synthetic |
| `config_olist.json` | **Xóa** (sau khi xác nhận tách hẳn khỏi Olist; hiện vẫn còn trong git history nếu đã commit) | Không còn phục vụ runtime Synthetic-only |
| `requirements.txt` | **Chỉnh sửa nhẹ** | Bổ sung `scipy` đã dùng thực tế ở EDA |
| `.gitignore` | **Giữ nguyên** hoặc tinh gọn theo cấu trúc thư mục cuối | Đảm bảo không commit file CSV lớn và `.joblib` |
| `README.md` | **Viết lại** | Đang phản ánh 100% Olist (BRL, 2017–2018, nguồn Kaggle) |
| `data/raw/`, `data/processed/`, `data/features/` (Olist) | **Xóa** hoặc **chuyển lưu trữ ngoài pipeline** (`archive/olist_local/` ignored) | Tránh trộn dữ liệu Olist với Synthetic |
| `data/synthetic/raw/synthetic_{products,orders,order_items}.csv`, `data/synthetic/processed/daily_delivered_revenue.csv` | **Giữ nguyên** (hoặc dời vào `data/{raw,processed}/` tùy chọn cấu trúc) | Dữ liệu chính xác đã qua kiểm thử |
| `data/synthetic/raw/synthetic_transactions.csv` | **Xóa khỏi pipeline chính** (hoặc đánh dấu bảng phụ không dùng) | Bản join dư thừa, thiếu `order_item_seq` gây 459 dòng trùng |
| `models/{ridge,random_forest,xgboost}/` (Olist) | **Xóa** (trước khi chạy lại Task 06 cho Synthetic) | Tránh nhầm trọng số Olist (BRL) với Synthetic (VND) |
| `reports/{data_profile,data_cleaning_report,eda_time_series_report,feature_engineering_report,model_training_report}.md` & `reports/{profiling,eda,validation}/*` | **Viết lại / Tạo lại** trên Synthetic (dọn bản Olist cũ để không lẫn số liệu `BRL` cũ vào báo cáo mới) | Mọi kết quả định lượng phải sinh từ dữ liệu Synthetic |
| `reports/synthetic_*.md`, `reports/project_current_state_audit.md` | **Giữ nguyên** | Tài liệu minh bạch quá trình thiết kế và chuyển đổi |
| `src/data/generate_synthetic_data.py` | **Giữ nguyên** (chỉ chỉnh nhẹ nếu quyết định ngừng xuất `synthetic_transactions.csv`) | Đang chạy ổn định, tái lập tốt |
| `src/features/build_features.py` | **Chỉnh sửa nhẹ** | Đổi docstring và `output_date_col` default sang `date`/`order_date` |
| `src/evaluation/metrics.py` | **Chỉnh sửa nhẹ** | Đổi docstring `(BRL)` → `(VND)` / `(currency units)` |
| `src/forecasting/recursive.py` | **Chỉnh sửa nhẹ** | Cập nhật ví dụ docstring từ `2017-01-05` sang `2023-01-01` |
| `src/models/train_models.py` | **Chỉnh sửa nhẹ** | Xóa `DEFAULT_VALIDATION_FOLDS` gắn cứng ngày Olist; dùng `build_expanding_folds` |
| `tests/test_synthetic_data.py` | **Chỉnh sửa nhẹ** | Cập nhật test fold nếu bỏ `DEFAULT_VALIDATION_FOLDS`, bổ sung test cho `build_features` & `recursive` với Synthetic |
| `notebooks/01_problem_definition.ipynb` .. `06_model_training_validation.ipynb` | **Viết lại / Cập nhật toàn bộ** theo từng Task với dữ liệu Synthetic & đọc đường dẫn động từ `config.json` | Hiện cả 6 notebook đều gắn cứng Olist và bị hỏng với `config.json` mới |

---

## 13. Risks and Potential Breaking Changes

1. **Rủi ro hỏng notebook ngay khi mở lại (`HIGH`) [Đã xác minh + Suy luận]:** `config.json` đã bỏ `price_column` và đổi `date_column` thành `"order_date"`. Chạy lại `01_problem_definition.ipynb` hoặc `03_data_cleaning_revenue.ipynb` trước khi viết lại notebook sẽ gây lỗi `AssertionError` / `KeyError`.
2. **Rủi ro lẫn lộn kết quả cũ – mới (`HIGH`) [Đã xác minh]:** Hiện các thư mục `reports/profiling/`, `reports/eda/`, `reports/validation/`, `models/` đang chứa kết quả của Olist (được `.gitignore` bỏ qua với `models/`, nhưng **được track trong Git** với `reports/`). Nếu không dọn/thay thế đồng bộ theo từng Task, báo cáo tổng hợp có thể vô tình trích dẫn nhầm số liệu Olist (`BRL`).
3. **Rủi ro xung đột `date_col` khi gọi `build_supervised_dataset` và `evaluate_config_across_folds` (`MEDIUM`) [Đã xác minh]:** `build_features.py` đang mặc định `output_date_col="order_purchase_timestamp"`. Khi triển khai Task 05–06 trên Synthetic, bắt buộc phải truyền nhất quán `output_date_col=CONFIG["date_column"]` (`"order_date"`) vào cả `build_supervised_dataset` lẫn `evaluate_config_across_folds`.
4. **Rủi ro sai lầm khi Profiling `synthetic_transactions.csv` (`MEDIUM`) [Đã xác minh]:** Nếu Task 02 đưa `synthetic_transactions.csv` vào kiểm tra duplicate theo toàn dòng, sẽ ghi nhận nhầm `459` dòng trùng lặp dù dữ liệu gốc `synthetic_order_items.csv` hoàn toàn không trùng khóa `(order_id, order_item_seq)`.
5. **Rủi ro nhãn `DEFAULT_VALIDATION_FOLDS` (`MEDIUM`) [Đã xác minh]:** Nếu notebook Task 06 mới vô tình import `DEFAULT_VALIDATION_FOLDS` thay vì `build_expanding_folds`, sẽ lọc ra 0 ngày validation trên dải ngày `2023–2024` và gây lỗi ngay.
6. **Rủi ro thang doanh thu thực tế (`LOW/DESIGN`) [Đã xác minh]:** Doanh thu thực tế sinh ra đang có mean `238.78 triệu VND/ngày` (thay vì khoảng ước tính ban đầu `65–125 triệu VND/ngày`). Cần xác nhận giữ nguyên mức này trước khi bước vào Task 02 EDA để không phải sinh lại dữ liệu giữa chừng.

---

## 14. Recommended Migration Order (Lộ trình đề xuất — Chưa thực hiện)

1. **Bước 1 — Chốt quyết định kiến trúc & quy mô dữ liệu với người dùng:**
   - Xác nhận giữ nguyên dữ liệu Synthetic đã phát sinh (~`238.8 triệu VND/ngày`) hay điều chỉnh tham số phát sinh.
   - Xác nhận có bỏ hẳn `synthetic_transactions.csv` khỏi tập raw chính hay giữ làm bảng phụ.
   - Xác nhận quyết định xử lý các artifact Olist cũ (`archive` vào nhánh/tag git trước đó rồi xóa khỏi nhánh làm việc chính, hay giữ song song).
2. **Bước 2 — Làm sạch `src/`, `tests/`, `requirements.txt` & `README.md`:**
   - Xử lý nốt các docstring/hằng số Olist còn lại trong `src/features/build_features.py`, `src/evaluation/metrics.py`, `src/forecasting/recursive.py`, `src/models/train_models.py`, `tests/test_synthetic_data.py`.
   - Bổ sung `scipy` vào `requirements.txt`.
3. **Bước 3 — Dọn dẹp artifact Olist cũ khỏi working directory (theo quyết định ở Bước 1):**
   - Dọn `data/{raw,processed,features}/`, `models/{ridge,random_forest,xgboost}/`, `reports/{profiling,eda,validation}/` và các báo cáo Olist cũ (hoặc giữ nguyên lịch sử qua Git commit trước khi chuyển đổi).
4. **Bước 4 — Triển khai tuần tự từng Task trên Synthetic Dataset:**
   - Cập nhật `01_problem_definition.ipynb` (đọc động từ `config.json`, VND, công thức `quantity * unit_price - discount_amount`).
   - Thực hiện tuần tự **Task 02** (Data Understanding) → **Task 03** (Cleaning & Target Verification) → **Task 04** (EDA & Time Series Diagnostics) → **Task 05** (Feature Engineering vào `data/synthetic/features/supervised_features.csv`) → **Task 06** (Temporal Validation 5 expanding folds dùng `build_expanding_folds`) → **Task 07** (Final Test Evaluation & 14-day Forecasting).
5. **Bước 5 — Cập nhật `README.md` và xác minh toàn bộ pipeline + unit tests trước khi commit/push theo yêu cầu người dùng.**
