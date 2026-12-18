# Báo cáo Data Understanding & Data Profiling (Synthetic-Only)

> **Đề tài:** *Nghiên cứu và ứng dụng các mô hình học máy trong dự báo doanh thu thương mại điện tử.*  
> **Nguồn dữ liệu:** Bộ dữ liệu mô phỏng **NovaCommerce** (`Synthetic`, `random_seed = 42`, `2023-01-01` → `2024-12-31`, đơn vị tiền tệ `VND`). Đây là dữ liệu giả lập phục vụ nghiên cứu, **không** phải dữ liệu giao dịch thực tế hay dữ liệu nội bộ của Beehexa.  
> **Notebook thực thi:** [notebooks/02_data_understanding.ipynb](file:///D:/Filehoc/beehexa/olist-revenue-forecasting/notebooks/02_data_understanding.ipynb)

---

## 1. Tổng quan Dataset & Schema

Toàn bộ dữ liệu Synthetic chuẩn hóa gồm 4 bảng CSV với tổng dung lượng ~19.25 MB:

| Bảng dữ liệu | Đường dẫn | Số dòng | Số cột | Dung lượng (Bytes) | Khóa chính (PK) |
| :--- | :--- | ---: | ---: | ---: | :--- |
| `synthetic_products.csv` | `data/synthetic/raw/` | 120 | 4 | 4,194 | `product_id` |
| `synthetic_orders.csv` | `data/synthetic/raw/` | 153,702 | 5 | 6,933,145 | `order_id` |
| `synthetic_order_items.csv` | `data/synthetic/raw/` | 237,262 | 7 | 13,222,611 | `(order_id, order_item_seq)` |
| `daily_delivered_revenue.csv` | `data/synthetic/processed/` | 731 | 4 | 21,963 | `date` |

- **Kiểu dữ liệu thực tế:** Toàn bộ các cột tiền tệ (`unit_price`, `discount_amount`, `daily_delivered_revenue`) và số lượng (`quantity`, `daily_order_count`, `daily_item_count`) đều là kiểu số nguyên `int64`. Các trường ngày (`order_date`, `date`) lưu dạng `YYYY-MM-DD` và parse thành công 100% sang `datetime` không phát sinh `NaT`.

---

## 2. Đánh giá Chất lượng Dữ liệu (Data Quality Assessment)

- **Missing values:** `0` ô thiếu trên toàn bộ `4` bảng (`0.00%`).
- **Duplicates:** `0` bản ghi trùng lặp hoàn toàn và `0` trùng lặp khóa chính trên cả `4` bảng.
- **Khóa ngoại (FK):** `0` bản ghi mồ côi (`order_items.order_id -> orders.order_id` và `order_items.product_id -> products.product_id` khớp `100%`).
- **Tính hợp lệ miền giá trị:**
  - `0` dòng `quantity <= 0` hoặc `unit_price <= 0`.
  - `0` dòng `discount_amount < 0` hoặc `discount_amount >= quantity * unit_price`.
  - `0` giá trị `order_status` hoặc `payment_status` nằm ngoài tập hợp lệ.
  - `0` ngày nằm ngoài phạm vi `[2023-01-01, 2024-12-31]`.

*Nhận xét:* Dữ liệu đầu vào đạt độ toàn vẹn kỹ thuật hoàn chỉnh, không cần loại bỏ hay điền khuyết bản ghi ở bước tiếp theo; trọng tâm Task 03 sẽ là tái xác nhận độc lập quy trình lọc và kiểm chứng chuỗi thời gian trước khi sang EDA.

---

## 3. Thống kê Mô tả & Quan hệ giữa các Bảng

### 3.1. Các biến số định lượng

| Biến | Đơn vị | Count | Mean | Median | Std | Min | Q1 (25%) | Q3 (75%) | IQR | Max |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `quantity` (order_items) | items/dòng | 237,262 | 1.29 | 1.0 | 0.66 | 1 | 1 | 1 | 0 | 5 |
| `unit_price` (products) | VND | 120 | 660,808.33 | 373,000 | 761,589.52 | 83,000 | 204,750 | 731,500 | 526,750 | 4,194,000 |
| `unit_price` (order_items) | VND | 237,262 | 632,027.47 | 402,000 | 683,882.46 | 83,000 | 212,000 | 766,000 | 554,000 | 4,194,000 |
| `discount_amount` | VND | 237,262 | 25,831.86 | 0 | 84,280.68 | 0 | 0 | 20,000 | 20,000 | 5,675,000 |
| `order_value` (all orders) | VND | 153,702 | 1,217,029.66 | 722,000 | 1,455,012.24 | 53,000 | 328,000 | 1,552,000 | 1,224,000 | 22,929,000 |
| `daily_delivered_revenue` | VND/ngày | 731 | 238,784,764.71 | 226,382,000 | 89,253,054.43 | 61,890,000 | 178,811,000 | 284,033,000 | 105,222,000 | 799,204,000 |

### 3.2. Các biến phân loại & Quan hệ bảng
- **Trạng thái đơn hàng (`order_status`):** `delivered` `143,239` (`93.19%`), `canceled` `7,363` (`4.79%`), `shipped` `1,888` (`1.23%`), `processing` `1,212` (`0.79%`).
- **Trạng thái thanh toán (`payment_status`):** `paid` `145,886` (`94.91%`), `refunded` `5,166` (`3.36%`), `failed` `2,197` (`1.43%`), `pending` `453` (`0.29%`).
- **Kiểm chứng quan hệ `order_status` vs. `payment_status`:**
  - Tất cả `143,239` đơn `delivered` đều có `payment_status == "paid"` (`0` đơn `delivered` chưa thanh toán).
  - Có `2,647` đơn có `payment_status == "paid"` nhưng chưa giao xong (`1,607` `shipped` + `1,040` `processing`). Do đó, điều kiện `paid` **không đồng nghĩa** `delivered`, bắt buộc lọc đồng thời cả hai điều kiện theo đúng định nghĩa target.
- **Độ phức tạp giỏ hàng & Ngành hàng:** Trung bình `1.54` dòng sản phẩm/đơn (`1.99` đơn vị sản phẩm/đơn, tối đa `4` dòng / `12` sản phẩm). Ngành hàng `electronics` đóng góp doanh thu gộp lớn nhất (`83.07` tỷ VND dù chỉ chiếm `17.38%` số dòng hàng) do đơn giá trung bình cao (`1.61` triệu VND), theo sau là `fashion` (`33.00` tỷ VND, chiếm nhiều dòng hàng nhất `24.82%`) và `home_living` (`31.36` tỷ VND).

*Nhận xét:* Các phân phối đơn giá, tỷ trọng đơn vị và mức chiết khấu đều lệch phải tự nhiên, phản ánh hành vi giỏ hàng đa ngành hàng.

---

## 4. Phân tích Target (`daily_delivered_revenue`) & Đối chiếu Raw Join

- **Liên tục lịch ngày:** `731` ngày liên tục (`2023-01-01` → `2024-12-31`), `0` ngày doanh thu bằng `0`, `0` giá trị null.
- **Phân phối:** Mean `238.78` triệu VND/ngày, Median `226.38` triệu VND/ngày, Std `89.25` triệu VND/ngày, `CV = 37.38%`, Skewness `1.3669`, Kurtosis `4.1689`.
- **Top ngày cao/thấp:** Cao nhất là `2024-11-28` (`799,204,000` VND, Black Friday giả lập, `672` đơn delivered & paid), `2024-12-13` (`722,564,000` VND), `2024-12-12` (`639,500,000` VND). Thấp nhất là `2023-01-28` (`61,890,000` VND, đầu năm 2023 cuối tuần).
- **Đối chiếu từng ngày từ raw tables (`orders JOIN order_items` lọc `delivered` + `paid`):**
  - Tổng doanh thu từ `daily_delivered_revenue.csv`: **`174,551,663,000` VND**
  - Tổng doanh thu tự tính lại từ raw join: **`174,551,663,000` VND**
  - Số ngày khác biệt: **`0` ngày**
  - Tổng sai lệch tuyệt đối: **`0` VND** | Sai lệch ngày lớn nhất: **`0` VND**

*Nhận xét:* Target `daily_delivered_revenue` nhất quán tuyệt đối từng ngày với dữ liệu chi tiết gốc; đây là chỉ tiêu doanh thu hàng hóa mô phỏng gán hồi cứu theo ngày đặt đơn, không phải doanh thu kế toán.

---

## 5. Đặc trưng Chuỗi thời gian & Kiểm chứng Quy luật Mô phỏng

- **Xu hướng theo nửa năm (`daily_delivered_revenue` trung bình):** `2023-H1` `182.60M` → `2023-H2` `230.43M` → `2024-H1` `242.16M` → `2024-H2` `299.07M` VND/ngày.
- **Chu kỳ thứ trong tuần:** Thứ Hai–Thứ Sáu đạt trung bình `251.86M` – `279.99M` VND/ngày (cao nhất Thứ Sáu `279.99M`), giảm rõ rệt vào Thứ Bảy (`187.47M`) và Chủ Nhật (`183.08M`).
- **Tự tương quan (ACF chuỗi gốc / sai phân bậc 1):**
  - Lag `1`: `0.4182` / `-0.3955`
  - Lag `7`: `0.4221` / `0.1731`
  - Lag `14`: `0.4439` / `0.2373`
  - Lag `21`: `0.4216` / `0.2883`
  - Lag `28`: `0.3537` / `0.1603`
- **Ngoại lai (`1.5 × IQR` = `[20.98M, 441.87M]` VND):** Có `17` ngày vượt ngưỡng trên (`10` ngày trùng `is_promo_period = 1`, `7` ngày là ngày thường có đỉnh nhu cầu / đơn giá trị lớn như `2024-04-29` đạt `605.17M` VND). Tất cả là điểm hợp lệ theo quy luật sinh dữ liệu, **không** phải lỗi dữ liệu và **không** được loại bỏ.
- **Đối chiếu 9 quy luật thiết kế trong dữ liệu:**
  - *Xác nhận rõ nét:* Weekly pattern (cuối tuần giảm ~20% đơn hàng), Promotion effect (`44` ngày promo tăng đơn `1.82x`, giảm giá `15.02%` vs `1.78%`, tỷ lệ hủy `7.48%` vs `4.48%`), AR(1) noise (lag-1 residual autocorr = `0.2753`), Negative Binomial overdispersion (`Var/Mean = 13.59` trong nhóm đồng nhất), Occasional spikes (`7/17` ngày vượt IQR ngoài khuyến mãi; `444` đơn hàng giá trị `>= 10` triệu VND).
  - *Thấy tín hiệu nhưng còn pha trộn / cần kiểm định sâu ở Task 04:* Logistic growth (`slope23 = 0.241`, `slope24 = 0.240` trên dữ liệu chưa khử mùa vụ Q4), Annual seasonality (Th11–12 gấp `1.48x` Th1–2 nhưng chỉ có `2` chu kỳ năm), Payday effect (`+6.51%` số đơn trên trung bình thô non-promo), Post-promo hangover (`-0.60%` trên trung bình thô `n = 18` ngày, chưa đủ tách biệt khỏi nền mùa vụ cuối năm).

---

## 6. Danh sách Biểu đồ đã tạo (`reports/data_understanding/`)

1. [01_categorical_distributions.png](file:///D:/Filehoc/beehexa/olist-revenue-forecasting/reports/data_understanding/01_categorical_distributions.png) — Phân phối `order_status`, `payment_status`, `category`, và số ngày khuyến mãi vs. ngày thường.
2. [02_order_value_and_price_by_category.png](file:///D:/Filehoc/beehexa/olist-revenue-forecasting/reports/data_understanding/02_order_value_and_price_by_category.png) — Boxplot đơn giá theo danh mục và histogram giá trị đơn hàng Delivered & Paid.
3. [03_daily_revenue_timeseries_and_distribution.png](file:///D:/Filehoc/beehexa/olist-revenue-forecasting/reports/data_understanding/03_daily_revenue_timeseries_and_distribution.png) — Chuỗi thời gian doanh thu ngày, histogram + KDE và boxplot.
4. [04_monthly_total_and_average_revenue.png](file:///D:/Filehoc/beehexa/olist-revenue-forecasting/reports/data_understanding/04_monthly_total_and_average_revenue.png) — Tổng doanh thu tháng (tỷ VND) và trung bình doanh thu ngày theo tháng (triệu VND).
5. [05_time_series_diagnostics_overview.png](file:///D:/Filehoc/beehexa/olist-revenue-forecasting/reports/data_understanding/05_time_series_diagnostics_overview.png) — Đường trung bình trượt 7/30 ngày, phân phối theo thứ, rolling std 30 ngày và ACF chuỗi gốc tới lag 35.

---

## 7. Kết luận & Hạn chế

- **Kết luận:** Bộ dữ liệu Synthetic có cấu trúc sạch, toàn vẹn 100%, chuỗi mục tiêu 731 ngày liên tục khớp tuyệt đối với bảng chi tiết và thể hiện đồng thời cả xu hướng, chu kỳ tuần, biến động khuyến mãi lẫn nhiễu tự tương quan — đủ độ phức tạp thực nghiệm để đánh giá các mô hình dự báo 14 ngày ở Task 05–07.
- **Hạn chế:** Dữ liệu là giả lập với độ dài `2` năm (`2023–2024`), không thể khái quát thành số liệu vận hành thực tế của doanh nghiệp; `is_promo_period` chỉ dùng giải thích lịch sử, tuyệt đối không đưa vào feature tương lai nếu không quan sát được trước forecast origin.
