# Báo cáo Data Cleaning & Revenue Validation (Task 03 — Synthetic-Only)

> **Đề tài:** *Nghiên cứu và ứng dụng các mô hình học máy trong dự báo doanh thu thương mại điện tử.*  
> **Dữ liệu:** Bộ dữ liệu mô phỏng **NovaCommerce** (`Synthetic`, `random_seed = 42`, `2023-01-01` → `2024-12-31`, đơn vị tiền tệ `VND`).  
> **Mã nguồn & Notebook thực thi:** [src/data/validate_synthetic_data.py](file:///D:/Filehoc/beehexa/olist-revenue-forecasting/src/data/validate_synthetic_data.py) và [notebooks/03_data_cleaning_validation.ipynb](file:///D:/Filehoc/beehexa/olist-revenue-forecasting/notebooks/03_data_cleaning_validation.ipynb)

---

## 1. Mục tiêu Validation & Phạm vi Dataset

- **Mục tiêu:** Xác minh toàn diện chất lượng dữ liệu trước khi bước sang chẩn đoán chuỗi thời gian (Task 04), chuẩn hóa cấu hình và quy trình tính target theo `config.json["target"]`, đối chiếu nhất quán từng ngày giữa bảng thô và chuỗi mục tiêu, kiểm tra tính liên tục thời gian cho bài toán dự báo `14` ngày, đồng thời tránh các thao tác can thiệp dữ liệu không cần thiết.
- **Dataset kiểm định:**
  - `data/synthetic/raw/synthetic_products.csv`: `120` dòng × `4` cột
  - `data/synthetic/raw/synthetic_orders.csv`: `153,702` dòng × `5` cột
  - `data/synthetic/raw/synthetic_order_items.csv`: `237,262` dòng × `7` cột
  - `data/synthetic/processed/daily_delivered_revenue.csv`: `731` dòng × `4` cột (`2023-01-01` → `2024-12-31`)

---

## 2. Kết quả Kiểm định Schema (`17/17 checks PASS`)

Thực thi bằng `validate_schema()` đọc trực tiếp từ cấu hình `config.json`:
- **Tên bảng & thứ tự cột:** `4/4` bảng khớp hoàn toàn schema quy định.
- **Kiểu số nguyên `int64` (`VND` và số lượng):** Toàn bộ `10/10` cột số nguyên (`products.unit_price`, `products.is_premium`, `orders.is_promo_period`, `order_items.{order_item_seq, quantity, unit_price, discount_amount}`, `daily.{daily_delivered_revenue, daily_order_count, daily_item_count}`) đều đạt `int64`, không bị chuyển sang `float64`.
- **Chuẩn ngày tháng & target:** `orders.order_date` (`153,702` dòng) và `daily.date` (`731` dòng) parse đúng định dạng `YYYY-MM-DD` với `0` lỗi (`NaT = 0`). `config["target"]` khớp 100% với các khóa tương thích cấp cao nhất trong `config.json`.

---

## 3. Kết quả Business Rule Validation (`20/20 rules PASS`)

Thực thi bằng `validate_business_rules()`:
- **Missing values:** `0` ô thiếu trên cả `4` bảng.
- **Miền giá trị sản phẩm & dòng hàng:** `0` vi phạm cho `quantity > 0`, `unit_price > 0`, `discount_amount >= 0`, `discount_amount < quantity * unit_price`, `category` hợp lệ (`6` ngành hàng), `is_premium in {0, 1}`.
- **Miền giá trị đơn hàng & chuỗi ngày:** `0` vi phạm cho `order_status in {"delivered", "canceled", "shipped", "processing"}`, `payment_status in {"paid", "refunded", "failed", "pending"}`, `is_promo_period in {0, 1}`, phạm vi ngày `[2023-01-01, 2024-12-31]`, và không có ngày nào `daily_delivered_revenue < 0`.

---

## 4. Kết quả Referential Integrity (`10/10 checks PASS`)

Thực thi bằng `validate_referential_integrity()`:
- **Primary Keys (`0` trùng, `0` null):** `products.product_id`, `orders.order_id`, `order_items.(order_id, order_item_seq)`, và `daily.date` đều duy nhất 100%.
- **Foreign Keys (`0` orphan records):** `order_items.order_id -> orders.order_id` và `order_items.product_id -> products.product_id` khớp 100% trên toàn bộ `237,262` dòng.

---

## 5. Chuẩn hóa Target Definition & Revenue Reconciliation (`731/731 ngày khớp tuyệt đối`)

### 5.1. Cấu hình hóa định nghĩa Target (`config.json["target"]`)
Quy tắc tính target được quản lý tập trung tại `config.json["target"]` và thực thi thống nhất qua `rebuild_daily_target()`:
- Lọc đồng thời `order_status == "delivered"` **VÀ** `payment_status == "paid"`.
- Công thức từng dòng: `quantity * unit_price - discount_amount` (`int64` VND, không làm tròn trước khi tổng hợp, không cộng phí vận chuyển).
- Nhóm theo `order_date` trên toàn bộ lịch ngày liên tục `[2023-01-01, 2024-12-31]`.
- Trên `153,702` đơn hàng: có **`143,239` đơn (`93.19%`)** hợp lệ (`delivered` + `paid`); **`2,647` đơn** có `paid` nhưng chưa `delivered` (`shipped`/`processing`) đã bị loại đúng quy định; **`0` đơn** `delivered` nhưng chưa `paid`.

### 5.2. Đối chiếu từng ngày (`reconcile_daily_target`)
| Chỉ tiêu đối chiếu | `daily_delivered_revenue.csv` | Rebuilt từ Raw Tables | Sai lệch |
| :--- | ---: | ---: | ---: |
| Số ngày so sánh | 731 | 731 | 0 ngày |
| Tổng doanh thu (VND) | 174,551,663,000 | 174,551,663,000 | **0 VND** |
| Mean doanh thu/ngày (VND) | 238,784,764.71 | 238,784,764.71 | **0.00 VND** |
| Median doanh thu/ngày (VND) | 226,382,000.00 | 226,382,000.00 | **0.00 VND** |
| Số ngày có giá trị khác nhau | — | — | **0 ngày** |
| Tổng sai lệch tuyệt đối | — | — | **0 VND** |
| Sai lệch ngày lớn nhất | — | — | **0 VND (`None`)** |

---

## 6. Kết quả Temporal Integrity

Thực thi bằng `validate_temporal_integrity()`:
- Khoảng thời gian: **`2023-01-01`** đến **`2024-12-31`** (`731` dòng / `731` ngày kỳ vọng).
- Thứ tự tăng dần nghiêm ngặt (`sorted_ascending = True`), bước nhảy giữa mọi cặp dòng liên tiếp đều đúng **`1` ngày** (`all_consecutive_1_day_steps = True`).
- `0` ngày thiếu, `0` ngày thừa, `0` ngày trùng, `0` null target, `0` target âm, kiểu dữ liệu target là `int64`.

---

## 7. Các vấn đề phát hiện, Thao tác Cleaning & Giả định Reporting Delay

### 7.1. Các lưu ý phát hiện
1. `2,647` đơn hàng ở trạng thái `shipped` hoặc `processing` đã ghi nhận `payment_status == "paid"`. Việc tách rõ điều kiện kép `delivered` + `paid` đảm bảo loại trừ chính xác các đơn chưa giao thành công.
2. `17` ngày vượt ngưỡng `1.5 × IQR` đều là phản ánh trung thực của chiến dịch khuyến mãi thiết kế và biến động nhu cầu/đơn giá trị lớn, không phải lỗi dữ liệu.
3. Cờ `is_promo_period` chỉ sử dụng trong mô tả/EDA; không tự động dùng làm đặc trưng tương lai khi chưa giả định lịch khuyến mãi biết trước tại forecast origin.

### 7.2. Các thao tác đã thực hiện vs. không thực hiện
- **Đã thực hiện:** Bổ sung khối cấu hình chuẩn `config.json["target"]`; xây dựng module validation độc lập, không làm biến đổi dữ liệu đầu vào (`src/data/validate_synthetic_data.py`); bổ sung `6` unit tests kiểm chứng trong `tests/test_validation.py`; thực thi đối chiếu toàn bộ qua `notebooks/03_data_cleaning_validation.ipynb`.
- **Không cần thực hiện (và lý do):**
  - *Không sửa hay xóa bất kỳ bản ghi nào trong raw/processed CSV:* vì `0` vi phạm schema, business rules, PK/FK và `0` VND sai lệch đối chiếu.
  - *Không xóa hay winsorize 17 ngày ngoại lai:* vì chúng là giao dịch hợp lệ theo cơ chế mô phỏng.
  - *Không tạo bản sao `daily_revenue_validated.csv`:* vì `data/synthetic/processed/daily_delivered_revenue.csv` đã đạt chuẩn `100%` (kiểu `int64` VND, `YYYY-MM-DD`, sắp xếp tăng dần 731 ngày) nên được xác nhận làm **canonical validated target dataset** trực tiếp cho Task 04.

### 7.3. Giả định về Gán Hồi Cứu & Reporting Delay
- Biến mục tiêu `daily_delivered_revenue` được tổng hợp theo `order_date` nhưng dựa trên hai trạng thái hoàn tất về sau (`delivered` và `paid`). Đây là **chỉ tiêu hàng hóa mô phỏng được gán hồi cứu về ngày đặt hàng**, **không** phải doanh thu kế toán phát sinh tức thời và không mặc định quan sát hoàn chỉnh ngay tại thời điểm đặt đơn trong thực tế.
- Trong nghiên cứu này, chuỗi lịch sử trước `forecast_origin` được giả định đã quan sát đầy đủ trạng thái giao nhận và thanh toán (chưa mô phỏng thêm `reporting delay` tại Task 03); giả định này được ghi nhận như một **giới hạn phương pháp luận** cho các bước đánh giá sau.

---

## 8. Kết luận về Mức độ Sẵn sàng cho Task 04

Toàn bộ dữ liệu Synthetic và file chuẩn **`data/synthetic/processed/daily_delivered_revenue.csv`** (`731` ngày, `int64` VND, `0` lỗi) đã **sẵn sàng hoàn toàn** cho **Task 04 — Exploratory Data Analysis & Time Series Diagnostics**.
