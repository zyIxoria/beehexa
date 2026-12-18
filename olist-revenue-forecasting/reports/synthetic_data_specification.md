# Đặc tả Dữ liệu Thương mại Điện tử Mô phỏng — NovaCommerce Dataset V2

> **Tuyên bố minh bạch:** Toàn bộ dữ liệu được đặc tả dưới đây là **dữ liệu mô phỏng (synthetic data)** được thiết kế với sự hỗ trợ của AI và phát sinh hoàn toàn bằng mã Python (`numpy.random.default_rng(42)`) phục vụ đề tài nghiên cứu *"Nghiên cứu và ứng dụng các mô hình học máy trong dự báo doanh thu thương mại điện tử"*. Dữ liệu này **không** phải dữ liệu giao dịch thực tế hay dữ liệu nội bộ của công ty Beehexa.

---

## 1. Bối cảnh doanh nghiệp giả định

- **Tên doanh nghiệp giả định:** **NovaCommerce** (một doanh nghiệp bán lẻ thương mại điện tử đa ngành hàng tại Việt Nam, hoàn toàn giả định).
- **Đơn vị tiền tệ:** Việt Nam Đồng (`VND`, các trường `unit_price`, `discount_amount` và `daily_delivered_revenue` lưu ở kiểu số nguyên `int64`, đơn giá niêm yết và giảm giá làm tròn về bội số `1,000 VND`).
- **Quy mô danh mục:** **120 sản phẩm (SKU)** thuộc **6 ngành hàng**: `electronics` (20 SKU), `fashion` (24 SKU), `home_living` (22 SKU), `beauty` (20 SKU), `sports` (16 SKU), `books_stationery` (18 SKU).
- **Trượt giá và hành vi giỏ hàng theo thời gian:** Đơn giá thực tế tại thời điểm đặt hàng trượt tăng nhẹ `+2.2%/năm` từ nền năm 2021; tỷ lệ đơn nhiều sản phẩm tăng nhẹ ở các năm trưởng thành và trong kỳ khuyến mãi.

---

## 2. Thời gian mô phỏng, Động học 5 năm và Phân chia thực nghiệm

- **Khoảng thời gian:** **60 tháng / 5 năm liên tục**, từ **`2021-01-01` đến `2025-12-31`** (**`1,826` ngày**, năm 2024 là năm nhuận).
- **Các pha động học đa chế độ (`src/data/generate_synthetic_data.py`):**
  1. **2021 (Mở rộng nhanh & gián đoạn Q3):** Khởi điểm `~120` đơn cơ sở/ngày, tăng tốc lên đỉnh cuối 2021 (`1.50x`), xen kẽ một nhịp nghẽn vận hành Q3/2021 (`2021-08-05 .. 2021-08-25`).
  2. **2022 (Điều chỉnh & suy giảm hậu mở cửa):** Lưu lượng giảm về đáy Q3/2022 (`1.12x`) trước khi ổn định cuối năm (`1.18x`), phản ánh giai đoạn suy giảm thực tế.
  3. **2023 (Ổn định & phục hồi):** Phục hồi dần (`1.18x -> 1.48x`) kèm một đột biến flash campaign giữa năm (`2023-07-18..19`).
  4. **2024 (Tăng trưởng bền vững):** Mở rộng đều (`1.48x -> 1.80x`).
  5. **2025 (Trưởng thành & bão hòa nhẹ cuối chu kỳ):** Tăng chậm nửa đầu năm (`1.88x`) rồi dịu nhẹ nửa cuối năm (`1.78x`) kèm một gián đoạn ngắn tháng 5 (`2025-05-14..17`).
- **Mùa vụ tuần, tháng, Tết Nguyên Đán & khuyến mãi:**
  - Chu kỳ tuần: Thứ Hai–Thứ Sáu cao (`1.03x–1.12x`), Thứ Bảy–Chủ Nhật thấp hơn (`0.84x–0.86x` và thu hẹp nhẹ về cuối kỳ).
  - Tết Nguyên Đán theo đúng ngày âm lịch từng năm (`2021-02-12`, `2022-02-01`, `2023-01-22`, `2024-02-10`, `2025-01-29`): tăng tốc mua sắm trước Tết (`Tết - 20d .. -5d`) và vùng trũng vận chuyển dịp Tết (`Tết - 2d .. +5d`).
  - Khuyến mãi ngày đôi (`3.3`, `6.6`, `9.9`, `10.10`), Flash Sale cuối quý, `8/3`, `20/10`, các sự kiện lớn Q4 (`11.11`, Black Friday đúng Thứ Sáu thứ tư của tháng 11, `12.12`) và hiệu ứng hụt cầu sau sale (`0.89x, 0.92x, 0.95x`).
- **Phân tách thời gian thực nghiệm (`config.json["temporal_split"]`):**
  - **Warm-up 28 ngày:** `2021-01-01` → `2021-01-28` (`forecast_origin` hợp lệ từ `2021-01-28` đến `2025-12-17`, gồm `1,785` mẫu supervised).
  - **Training ban đầu (Fold 1, purged 14 ngày):** `2021-01-28` → `2023-12-20` (`1,057` mẫu).
  - **Validation (`26` Expanding Folds × `14` ngày):** `2024-01-04` → `2025-01-01` (`364` ngày trọn năm 2024).
  - **Final Test Holdout (`26` Rolling-Origin Windows × `14` ngày):** `2025-01-02` → `2025-12-31` (`364` ngày trọn năm 2025).

---

## 3. Schema các bảng dữ liệu (`data/synthetic/`)

- `raw/synthetic_products.csv`: `120` dòng × `4` cột (`product_id`, `category`, `unit_price`, `is_premium`).
- `raw/synthetic_orders.csv`: `349,574` dòng × `5` cột (`order_id`, `order_date`, `order_status`, `payment_status`, `is_promo_period`).
- `raw/synthetic_order_items.csv`: `566,239` dòng × `7` cột (`order_id`, `order_item_seq`, `product_id`, `category`, `quantity`, `unit_price`, `discount_amount`).
- `processed/daily_delivered_revenue.csv`: `1,826` dòng × `4` cột (`date`, `daily_delivered_revenue`, `daily_order_count`, `daily_item_count`).

---

## 4. Quy tắc biến mục tiêu (`daily_delivered_revenue`)

$$\text{daily\_delivered\_revenue}[d] = \sum_{i \in \text{ValidItems}(d)} \big(\text{quantity}_i \times \text{unit\_price}_i - \text{discount\_amount}_i\big)$$

Chỉ tính các đơn thỏa mãn đồng thời `order_status == "delivered"` và `payment_status == "paid"`, nhóm theo `order_date`, **không** bao gồm phí vận chuyển. Đây là giá trị hàng hóa giao thành công được xác định hồi cứu theo ngày đặt hàng, không phải doanh thu kế toán.
