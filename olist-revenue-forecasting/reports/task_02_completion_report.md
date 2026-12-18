# Báo cáo Hoàn thành Task 02 — Data Understanding & Data Profiling (Synthetic-Only)

> **Ngày hoàn thành:** `2026-12-18`  
> **Dự án:** *Nghiên cứu và ứng dụng các mô hình học máy trong dự báo doanh thu thương mại điện tử* (`D:\Filehoc\beehexa\olist-revenue-forecasting`)  
> **Phạm vi:** Chỉ thực hiện **Task 02 (Data Understanding & Data Profiling)** trên bộ dữ liệu Synthetic hiện có.

---

## 1. Danh sách file mới

- [notebooks/02_data_understanding.ipynb](file:///D:/Filehoc/beehexa/olist-revenue-forecasting/notebooks/02_data_understanding.ipynb) — Notebook Data Understanding & Profiling (10 phần, đọc động `config.json` và 4 CSV Synthetic).
- [reports/data_understanding_report.md](file:///D:/Filehoc/beehexa/olist-revenue-forecasting/reports/data_understanding_report.md) — Báo cáo tổng hợp kết quả Data Profiling bằng tiếng Việt.
- [reports/task_02_completion_report.md](file:///D:/Filehoc/beehexa/olist-revenue-forecasting/reports/task_02_completion_report.md) — Báo cáo nghiệm thu Task 02 này.
- Thư mục biểu đồ `reports/data_understanding/` gồm 5 file PNG:
  - `01_categorical_distributions.png` (126,091 bytes)
  - `02_order_value_and_price_by_category.png` (69,507 bytes)
  - `03_daily_revenue_timeseries_and_distribution.png` (277,363 bytes)
  - `04_monthly_total_and_average_revenue.png` (148,422 bytes)
  - `05_time_series_diagnostics_overview.png` (279,280 bytes)

---

## 2. Danh sách file đã chỉnh sửa

- **Không có** file mã nguồn (`src/`), cấu hình (`config.json`), dữ liệu (`data/synthetic/raw/`, `data/synthetic/processed/`), hay `tests/` nào bị chỉnh sửa trong Task 02. *(Lưu ý: `notebooks/02_data_understanding.ipynb` thay thế trạng thái `D` từ Phase 1 thành file mới hoàn chỉnh trên Git working tree.)*

---

## 3. Dataset thực tế đã phân tích

| File | Số dòng | Số cột | Kích thước | Trạng thái |
| :--- | ---: | ---: | ---: | :--- |
| `data/synthetic/raw/synthetic_products.csv` | 120 | 4 | 4,194 B | Giữ nguyên bản gốc |
| `data/synthetic/raw/synthetic_orders.csv` | 153,702 | 5 | 6,933,145 B | Giữ nguyên bản gốc |
| `data/synthetic/raw/synthetic_order_items.csv` | 237,262 | 7 | 13,222,611 B | Giữ nguyên bản gốc |
| `data/synthetic/processed/daily_delivered_revenue.csv` | 731 | 4 | 21,963 B | Giữ nguyên bản gốc |

---

## 4. Kết quả Profiling chính

- **Missingness & Duplicates:** `0` giá trị thiếu, `0` bản ghi trùng hoàn toàn, `0` trùng lặp khóa chính (`product_id`, `order_id`, `(order_id, order_item_seq)`, `date`), `0` orphan FK trên toàn bộ `237,262` dòng sản phẩm.
- **Dtypes & Validity:** Toàn bộ cột tiền tệ và số lượng đều là `int64`; ngày tháng parse 100%; `0` vi phạm các quy tắc `quantity <= 0`, `unit_price <= 0`, `discount_amount < 0`, `discount_amount >= quantity * unit_price`.
- **Target `daily_delivered_revenue` (`731` ngày `2023-01-01` → `2024-12-31`):**
  - Tổng doanh thu: **`174,551,663,000` VND** | Ngày bằng `0`: **`0`** | Ngày null: **`0`**.
  - Mean: **`238,784,764.71` VND/ngày** | Median: **`226,382,000` VND/ngày** | Std: **`89,253,054.43` VND** (`CV = 37.38%`).
  - Min: **`61,890,000` VND** | Q1: **`178,811,000` VND** | Q3: **`284,033,000` VND** | Max: **`799,204,000` VND**.
- **Quan hệ trạng thái:** `143,239` đơn `delivered` đều `paid` (`100%`), trong khi `2,647` đơn `paid` đang ở trạng thái `shipped` (`1,607`) hoặc `processing` (`1,040`).

---

## 5. Kết quả Target Reconciliation

Đối chiếu từng ngày giữa `synthetic_orders JOIN synthetic_order_items` (lọc đồng thời `order_status == "delivered"` AND `payment_status == "paid"`, tính `quantity * unit_price - discount_amount`) và `daily_delivered_revenue.csv`:

- Tổng doanh thu CSV: **`174,551,663,000` VND**
- Tổng doanh thu tính từ raw tables: **`174,551,663,000` VND**
- Số ngày có giá trị khác nhau: **`0` ngày**
- Tổng sai lệch tuyệt đối: **`0` VND**
- Sai lệch ngày lớn nhất: **`0` VND**

---

## 6. Các vấn đề & Lưu ý phát hiện

1. **Tác động chồng lấp giữa mùa vụ Q4 và xu hướng tăng trưởng / post-promo hangover:** Khi kiểm chứng trên trung bình thô, mức tăng `2024-H1 -> 2024-H2` (`+39.1` đơn/ngày) cao hơn nhẹ `2023-H1 -> 2023-H2` (`+33.9` đơn/ngày) do mùa vụ Q4, và hiệu ứng `post-promo hangover` chỉ đạt `-0.60%` trên `n = 18` ngày thô — cần tách bằng mô hình xu hướng/mùa vụ ở Task 04 thay vì kết luận vội.
2. **17 ngày vượt ngưỡng `1.5 × IQR` (`> 441.87M` VND):** Gồm `10` ngày khuyến mãi lớn và `7` ngày thường có đột biến nhu cầu/đơn giá trị lớn; tất cả là dữ liệu hợp lệ và phải giữ nguyên.
3. **Kiểm soát rò rỉ dữ liệu:** Cột `is_promo_period` hiện diện trong `synthetic_orders.csv` chỉ phục vụ phân tích lịch sử ở Task 02–04; không mặc định đưa vào tập feature dự báo tương lai ở Task 05+.

---

## 7. Danh sách biểu đồ đã tạo

1. [01_categorical_distributions.png](file:///D:/Filehoc/beehexa/olist-revenue-forecasting/reports/data_understanding/01_categorical_distributions.png)
2. [02_order_value_and_price_by_category.png](file:///D:/Filehoc/beehexa/olist-revenue-forecasting/reports/data_understanding/02_order_value_and_price_by_category.png)
3. [03_daily_revenue_timeseries_and_distribution.png](file:///D:/Filehoc/beehexa/olist-revenue-forecasting/reports/data_understanding/03_daily_revenue_timeseries_and_distribution.png)
4. [04_monthly_total_and_average_revenue.png](file:///D:/Filehoc/beehexa/olist-revenue-forecasting/reports/data_understanding/04_monthly_total_and_average_revenue.png)
5. [05_time_series_diagnostics_overview.png](file:///D:/Filehoc/beehexa/olist-revenue-forecasting/reports/data_understanding/05_time_series_diagnostics_overview.png)

---

## 8. Kết quả chạy Notebook

- Lệnh thực thi: `.\.venv\Scripts\python.exe -m jupyter nbconvert --to notebook --execute --inplace notebooks\02_data_understanding.ipynb`
- Kết quả: Exit code `0`, toàn bộ `8` cell code chạy tuần tự thành công không có exception, ghi đè kết quả thực thi đầy đủ (`874,984` bytes) và xuất đủ `5` biểu đồ PNG.

---

## 9. Kết quả Unit Tests

- Lệnh chạy: `.\.venv\Scripts\python.exe -m unittest discover -s tests -v`
- Kết quả: **`11/11` tests PASSED (`OK`, `29.960s`)**, `0` fail, `0` skipped.

---

## 10. Git Status

- Branch: `main...origin/main [ahead 3]` (không commit/push/reset).
- Các thay đổi trên working tree gồm các thay đổi từ Phase 1 cộng thêm `notebooks/02_data_understanding.ipynb` (được tạo mới thay thế bản xóa trước đó), thư mục `reports/data_understanding/`, `reports/data_understanding_report.md`, và `reports/task_02_completion_report.md`.
- Không phát sinh thêm file hay tham chiếu Olist mới.

---

## 11. Các vấn đề chưa giải quyết

- Cần kiểm định sâu hơn tính dừng (ADF), ACF/PACF sau sai phân bậc 1, và hồi quy kiểm soát tự tương quan (HAC/Newey-West) ở **Task 04** để tách rõ xu hướng vs. mùa vụ tuần vs. tín hiệu payday/hangover.
- Chưa thực hiện **Task 03** (xác thực/làm sạch chuẩn hóa dữ liệu và chốt chuỗi đầu vào) và các Task 04–07 tiếp theo.

---

## 12. Xác nhận giới hạn phạm vi

Xác nhận **chỉ hoàn thành Task 02 — Data Understanding & Data Profiling**:
- Không sinh lại hoặc sửa dữ liệu Synthetic trong `data/synthetic/`.
- Không loại bỏ hoặc winsorize outlier.
- Không tạo feature engineering hay `supervised_features.csv`.
- Không huấn luyện hoặc đánh giá mô hình.
- Không viết Notebook 03 trở đi và không commit/push Git.
