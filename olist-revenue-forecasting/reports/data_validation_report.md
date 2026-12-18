# Báo cáo Kiểm định Chất lượng và Chuẩn hóa Dữ liệu (Data Validation Report) — Task 03

**Đề tài:** Nghiên cứu và ứng dụng các mô hình học máy trong dự báo doanh thu thương mại điện tử  
**Notebook nguồn:** [notebooks/03_data_cleaning_validation.ipynb](file:///D:/Filehoc/beehexa/olist-revenue-forecasting/notebooks/03_data_cleaning_validation.ipynb)  
**Module kiểm định:** [src/data/validate_synthetic_data.py](file:///D:/Filehoc/beehexa/olist-revenue-forecasting/src/data/validate_synthetic_data.py)

---

## 1. Kết quả 5 Tầng Kiểm định Toàn vẹn

1. **Schema & Integer VND Dtypes (`validate_schema`):** **PASS** — Đúng tên bảng, cột, định dạng `YYYY-MM-DD` và kiểu `int64` cho toàn bộ cột số lượng/tiền tệ.
2. **Business Rules & Domain Bounds (`validate_business_rules`):** **PASS** — `0` vi phạm across tất cả các bảng (`quantity > 0`, `unit_price > 0`, `0 <= discount_amount < quantity * unit_price`, trạng thái đơn/thanh toán và phạm vi ngày `[2021-01-01, 2025-12-31]` hợp lệ).
3. **Referential Integrity (`validate_referential_integrity`):** **PASS** — `0` trùng khóa chính (`product_id`, `order_id`, `(order_id, order_item_seq)`, `date`), `0` bản ghi mồ côi.
4. **Daily Revenue Reconciliation (`rebuild_daily_target` & `reconcile_daily_target`):** **PASS (Exact Match)** — Đối chiếu lại từng ngày từ `orders` lọc đồng thời `order_status == "delivered"` và `payment_status == "paid"` JOIN `order_items` tính `SUM(quantity * unit_price - discount_amount)` khớp `daily_delivered_revenue.csv` trên cả `1,826/1,826` ngày (`diff_days_count = 0`, `sum_abs_diff_vnd = 0`, tổng đối soát nguyên `436,376,558,000 VND`, tương đương `436,376.56M VND`).
5. **Temporal Integrity (`validate_temporal_integrity`):** **PASS** — Chuỗi ngày tăng nghiêm ngặt từ `2021-01-01` đến `2025-12-31` (`1,826` ngày liên tục, `0` ngày thiếu, `0` ngày trùng).

## 2. Chính sách Xử lý Dữ liệu

Không thực hiện xóa, cắt ngưỡng hay winsorize trên `30` ngày vượt ngưỡng `1.5 × IQR` vì toàn bộ đều là giao dịch hợp lệ phản ánh mùa khuyến mãi và đơn giá trị cao. Chuỗi chuẩn `data/synthetic/processed/daily_delivered_revenue.csv` sẵn sàng cho EDA (Task 04) và Feature Engineering (Task 05).
