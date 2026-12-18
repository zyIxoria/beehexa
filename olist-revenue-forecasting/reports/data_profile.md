# Báo cáo Data Profiling — Bộ dữ liệu Olist Brazilian E-Commerce

> **Phạm vi:** Task 02 — Data Understanding & Data Profiling. Mọi số liệu dưới đây được trích xuất trực tiếp từ 4 file CSV gốc trong `data/raw/` thông qua notebook [02_data_understanding.ipynb](../notebooks/02_data_understanding.ipynb). Không có dữ liệu gốc nào bị chỉnh sửa, lọc bỏ hay làm sạch trong bước này.

---

## 1. Nguồn dữ liệu

- **Tên bộ dữ liệu:** Brazilian E-Commerce Public Dataset by Olist
- **Nguồn chính thức:** [Kaggle — Olist Brazilian E-Commerce](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce)
- **Lưu ý phạm vi:** Đây là bộ dữ liệu nghiên cứu công khai, không phải dữ liệu nội bộ của Beehexa.

---

## 2. Danh sách bảng và quy mô từng bảng

| Tên bảng | Tên file CSV | Kích thước (bytes) | Kích thước (MB) | Số dòng | Số cột | Bộ nhớ Pandas (MB) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `orders` | `olist_orders_dataset.csv` | 17,654,914 | 16.8370 | 99,441 | 8 | 21.95 |
| `order_items` | `olist_order_items_dataset.csv` | 15,438,671 | 14.7235 | 112,650 | 7 | 18.37 |
| `products` | `olist_products_dataset.csv` | 2,379,446 | 2.2692 | 32,951 | 9 | 3.73 |
| `category_translation` | `product_category_name_translation.csv` | 2,613 | 0.0025 | 71 | 2 | 0.00 |

File tổng hợp: [table_overview.csv](profiling/table_overview.csv)

---

## 3. Schema và kiểu dữ liệu (`dtype`)

### 3.1 `olist_orders_dataset.csv` (`orders` — 99,441 dòng × 8 cột)

| Cột | Kiểu dữ liệu | Số giá trị khác rỗng | Số giá trị duy nhất |
| :--- | :--- | ---: | ---: |
| `order_id` | `str` | 99,441 | 99,441 |
| `customer_id` | `str` | 99,441 | 99,441 |
| `order_status` | `str` | 99,441 | 8 |
| `order_purchase_timestamp` | `str` | 99,441 | 98,875 |
| `order_approved_at` | `str` | 99,281 | 90,733 |
| `order_delivered_carrier_date` | `str` | 97,658 | 81,018 |
| `order_delivered_customer_date` | `str` | 96,476 | 95,664 |
| `order_estimated_delivery_date` | `str` | 99,441 | 459 |

### 3.2 `olist_order_items_dataset.csv` (`order_items` — 112,650 dòng × 7 cột)

| Cột | Kiểu dữ liệu | Số giá trị khác rỗng | Số giá trị duy nhất |
| :--- | :--- | ---: | ---: |
| `order_id` | `str` | 112,650 | 98,666 |
| `order_item_id` | `int64` | 112,650 | 21 |
| `product_id` | `str` | 112,650 | 32,951 |
| `seller_id` | `str` | 112,650 | 3,095 |
| `shipping_limit_date` | `str` | 112,650 | 93,318 |
| `price` | `float64` | 112,650 | 5,968 |
| `freight_value` | `float64` | 112,650 | 6,999 |

### 3.3 `olist_products_dataset.csv` (`products` — 32,951 dòng × 9 cột)

| Cột | Kiểu dữ liệu | Số giá trị khác rỗng | Số giá trị duy nhất |
| :--- | :--- | ---: | ---: |
| `product_id` | `str` | 32,951 | 32,951 |
| `product_category_name` | `str` | 32,341 | 73 |
| `product_name_lenght` | `float64` | 32,341 | 66 |
| `product_description_lenght` | `float64` | 32,341 | 2,960 |
| `product_photos_qty` | `float64` | 32,341 | 19 |
| `product_weight_g` | `float64` | 32,949 | 2,204 |
| `product_length_cm` | `float64` | 32,949 | 99 |
| `product_height_cm` | `float64` | 32,949 | 102 |
| `product_width_cm` | `float64` | 32,949 | 95 |

### 3.4 `product_category_name_translation.csv` (`category_translation` — 71 dòng × 2 cột)

| Cột | Kiểu dữ liệu | Số giá trị khác rỗng | Số giá trị duy nhất |
| :--- | :--- | ---: | ---: |
| `product_category_name` | `str` | 71 | 71 |
| `product_category_name_english` | `str` | 71 | 71 |

*(Lưu ý: Tất cả các cột timestamp đang ở kiểu `str` trong file CSV thô và cần chuyển đổi sang `datetime` khi làm sạch dữ liệu.)*

---

## 4. Missing Values

Tổng số ô thiếu trên từng bảng:
- `orders`: **4,908** ô thiếu (trên 3 cột)
- `order_items`: **0** ô thiếu
- `products`: **2,448** ô thiếu (trên 8 cột)
- `category_translation`: **0** ô thiếu

Chi tiết các cột có `missing_count > 0` (toàn bộ bảng lưu tại [missing_values.csv](profiling/missing_values.csv)):

| Bảng | Cột | Tổng dòng | Số ô thiếu | Tỷ lệ thiếu (%) |
| :--- | :--- | ---: | ---: | ---: |
| `orders` | `order_delivered_customer_date` | 99,441 | 2,965 | 2.9817% |
| `orders` | `order_delivered_carrier_date` | 99,441 | 1,783 | 1.7930% |
| `orders` | `order_approved_at` | 99,441 | 160 | 0.1609% |
| `products` | `product_category_name` | 32,951 | 610 | 1.8512% |
| `products` | `product_name_lenght` | 32,951 | 610 | 1.8512% |
| `products` | `product_description_lenght` | 32,951 | 610 | 1.8512% |
| `products` | `product_photos_qty` | 32,951 | 610 | 1.8512% |
| `products` | `product_weight_g` | 32,951 | 2 | 0.0061% |
| `products` | `product_length_cm` | 32,951 | 2 | 0.0061% |
| `products` | `product_height_cm` | 32,951 | 2 | 0.0061% |
| `products` | `product_width_cm` | 32,951 | 2 | 0.0061% |

**Nhận xét:** Các cột cốt lõi phục vụ xây dựng biến mục tiêu (`orders.order_id`, `orders.order_status`, `orders.order_purchase_timestamp`, `order_items.order_id`, `order_items.price`) đều **không có giá trị thiếu (0%)**.

---

## 5. Duplicates

File tổng hợp: [duplicate_summary.csv](profiling/duplicate_summary.csv)

| Bảng | Tổng dòng | Trùng hoàn toàn | Tỷ lệ trùng (%) | Khóa chính kiểm tra | Trùng khóa chính | Duy nhất 100% |
| :--- | ---: | ---: | ---: | :--- | ---: | :---: |
| `orders` | 99,441 | 0 | 0.0000% | `order_id` | 0 | True |
| `order_items` | 112,650 | 0 | 0.0000% | `order_id + order_item_id` | 0 | True |
| `products` | 32,951 | 0 | 0.0000% | `product_id` | 0 | True |
| `category_translation` | 71 | 0 | 0.0000% | `product_category_name` | 0 | True |

**Phân biệt riêng cho `order_items`:**
- Tổng số dòng `order_items`: **112,650**
- Số `order_id` duy nhất trong `order_items`: **98,666**
- Số đơn hàng có từ 2 dòng sản phẩm trở lên: **9,803**
- Số bản ghi trùng cặp `(order_id, order_item_id)`: **0**. Việc lặp lại `order_id` với `order_item_id` tăng dần là hoàn toàn hợp lệ cho đơn hàng nhiều sản phẩm.

---

## 6. Phân phối trạng thái đơn hàng (`Order Status Distribution`)

File tổng hợp: [order_status_distribution.csv](profiling/order_status_distribution.csv)

| `order_status` | Số lượng đơn hàng | Tỷ lệ (%) |
| :--- | ---: | ---: |
| `delivered` | 96,478 | 97.0203% |
| `shipped` | 1,107 | 1.1132% |
| `canceled` | 625 | 0.6285% |
| `unavailable` | 609 | 0.6124% |
| `invoiced` | 314 | 0.3158% |
| `processing` | 301 | 0.3027% |
| `created` | 5 | 0.0050% |
| `approved` | 2 | 0.0020% |

**Vai trò trong bài toán:** Trạng thái `delivered` chiếm **97.0203%** (96,478 / 99,441 đơn). Theo `config.json`, đây là trạng thái duy nhất được giữ lại ở Task 03 để tính `daily_delivered_revenue`.

---

## 7. Khoảng thời gian dữ liệu (`Date Range`)

Phân tích trên `orders.order_purchase_timestamp` (bản sao phân tích riêng):
- **Tổng số bản ghi:** 99,441
- **Số giá trị không chuyển đổi được (`NaT`):** 0
- **Thời điểm đặt hàng sớm nhất:** `2016-09-04 21:15:19`
- **Thời điểm đặt hàng muộn nhất:** `2018-10-17 17:30:18`
- **Khoảng thời gian bao phủ:** 774 ngày (tính cả ngày đầu và ngày cuối)

**Đặc điểm mật độ đơn hàng theo tháng:**
- Giai đoạn đầu (`2016-09` đến `2016-12`) rất thưa: `2016-09` có 4 đơn (1 `delivered`), `2016-10` có 324 đơn (265 `delivered`), `2016-11` có **0 đơn**, `2016-12` có 1 đơn (1 `delivered`).
- Giai đoạn chính từ `2017-01` đến `2018-08` có mật độ đơn đều đặn (từ 800 đến 7,544 đơn/tháng; đỉnh điểm tại `2017-11` với 7,544 tổng đơn và 7,289 đơn `delivered`).
- Giai đoạn cuối (`2018-09` và `2018-10`) thưa đột ngột: `2018-09` chỉ có 16 đơn (và **0** đơn `delivered`), `2018-10` chỉ có 4 đơn (và **0** đơn `delivered`).

---

## 8. Tính toàn vẹn khóa liên kết (`Key Integrity`)

File tổng hợp: [key_integrity.csv](profiling/key_integrity.csv)

| Quan hệ bảng | Khóa liên kết | Số bản ghi khớp | Số bản ghi không khớp | Tỷ lệ khớp (%) | Ghi chú thực tế |
| :--- | :--- | ---: | ---: | ---: | :--- |
| `Orders <-> Order Items` | `order_id` | 98,666 `order_id` | 0 từ `order_items` | 100.0000% | 0 `order_id` trong `order_items` thiếu ở `orders`; có **775** `order_id` trong `orders` không có dòng item nào (`unavailable`: 603, `canceled`: 164, `created`: 5, `invoiced`: 2, `shipped`: 1 — **0 đơn `delivered`**). |
| `Order Items <-> Products` | `product_id` | 112,650 dòng | 0 dòng | 100.0000% | Toàn bộ 32,951 `product_id` duy nhất trong `order_items` đều tồn tại trong `products`. |
| `Products <-> Category Translation` | `product_category_name` | 32,328 sản phẩm | 623 sản phẩm | 98.1093% | 610 sản phẩm thiếu `product_category_name` (`NaN`) và 13 sản phẩm thuộc 2 danh mục chưa có trong bảng dịch: `pc_gamer`, `portateis_cozinha_e_preparadores_de_alimentos`. |

---

## 9. Các vấn đề cần xử lý ở Task 03 (`Data Cleaning and Daily Revenue Dataset Construction`)

1. **Chuyển đổi kiểu dữ liệu thời gian:** Ép kiểu `order_purchase_timestamp` (và các cột ngày liên quan nếu cần kiểm chứng) từ `str` sang `datetime`, trích xuất ngày lịch `d`.
2. **Lọc trạng thái đơn hàng:** Giữ lại `order_status == "delivered"` (96,478 đơn hàng) theo đúng cấu hình nghiên cứu.
3. **Xử lý khoảng thời gian biên thưa dữ liệu và ngày không phát sinh giao dịch:** Cần kiểm tra và đưa ra quy tắc rõ ràng cho giai đoạn `2016-09`–`2016-12` (có tháng 0 đơn) và `2018-09`–`2018-10` (0 đơn `delivered`), đồng thời đảm bảo trục ngày `D` liên tục (điền 0 cho các ngày hợp lệ trong phạm vi chuỗi nhưng không có đơn `delivered` nếu giữ trong khung thời gian phân tích).
4. **Kiểm tra phân phối `price` và phát hiện ngoại lai (chỉ nhận diện, xử lý có kiểm soát):** Đảm bảo sử dụng `order_items.price` (loại trừ `freight_value`) khi cộng dồn thành `daily_delivered_revenue`.
5. **Xử lý danh mục sản phẩm (nếu dùng trong phân tích mô tả bổ trợ):** Gán nhãn fallback (ví dụ `"unknown"` / giữ nguyên tên gốc) cho 610 sản phẩm thiếu danh mục và 2 danh mục thiếu bản dịch (`pc_gamer`, `portateis_cozinha_e_preparadores_de_alimentos`).
