# Đặc tả Dữ liệu Thương mại Điện tử Mô phỏng (Phase B — Synthetic Data Specification)

> **Tuyên bố minh bạch:** Toàn bộ dữ liệu được đặc tả dưới đây là **dữ liệu mô phỏng (synthetic data)** được thiết kế với sự hỗ trợ của AI và phát sinh hoàn toàn bằng mã Python có kiểm soát random seed phục vụ đề tài nghiên cứu *"Nghiên cứu và ứng dụng các mô hình học máy trong dự báo doanh thu thương mại điện tử"*. Dữ liệu này **không** phải dữ liệu giao dịch thực tế hay dữ liệu nội bộ của công ty Beehexa.

---

## 1. Bối cảnh doanh nghiệp giả định

- **Tên doanh nghiệp giả định:** **NovaCommerce** (một doanh nghiệp bán lẻ thương mại điện tử đa ngành hàng quy mô vừa, hoàn toàn giả định).
- **Thị trường & Đơn vị tiền tệ:** Thị trường thương mại điện tử Việt Nam giả định, sử dụng đơn vị tiền tệ **`VND`** (Việt Nam Đồng; các trường `unit_price`, `discount_amount` và `daily_delivered_revenue` sử dụng kiểu số nguyên `int64` VND, đơn giá niêm yết và giảm giá làm tròn về bội số `1,000 VND`).
- **Quy mô hoạt động giả định:**
  - Danh mục **120 sản phẩm (SKU)** phân bổ qua **6 ngành hàng**.
  - Lưu lượng đơn hàng mục tiêu trung bình từ khoảng **150 đơn/ngày** ở đầu kỳ (đầu năm 2023) tăng trưởng dần lên khoảng **235 đơn/ngày** ở cuối kỳ (cuối năm 2024); doanh thu hàng hóa giao thành công trung bình và khoảng biến động/ngày thực tế sẽ được kiểm tra sau khi phát sinh dữ liệu (mức tham chiếu thiết kế ban đầu quanh **65–125 triệu VND/ngày**, không mặc định trước khi đo đạc thực tế).
- **Danh mục 6 ngành hàng sản phẩm:**

| Mã danh mục | Tên danh mục | Số SKU | Khoảng đơn giá (`unit_price`, VND) | Tỷ trọng nhu cầu cơ sở | Độ nhạy khuyến mãi |
| :--- | :--- | ---: | :---: | ---: | :---: |
| `electronics` | Điện tử & Phụ kiện | 20 | `250,000 – 4,500,000` | `18%` | Cao (`1.35x`) |
| `fashion` | Thời trang & Phụ kiện | 24 | `150,000 – 1,200,000` | `24%` | Rất cao (`1.50x`) |
| `home_living` | Nhà cửa & Đời sống | 22 | `120,000 – 2,200,000` | `18%` | Trung bình (`1.20x`) |
| `beauty` | Làm đẹp & Chăm sóc cá nhân | 20 | `100,000 – 1,100,000` | `18%` | Cao (`1.35x`) |
| `sports` | Thể thao & Dã ngoại | 16 | `180,000 – 2,500,000` | `12%` | Trung bình (`1.15x`) |
| `books_stationery` | Sách & Văn phòng phẩm | 18 | `50,000 – 450,000` | `10%` | Thấp (`1.05x`) |

---

## 2. Thời gian mô phỏng và phân chia thực nghiệm dự kiến

- **Thời gian mô phỏng:** **24 tháng liên tục** theo ngày, từ **`2023-01-01` đến `2024-12-31`** (**`731` ngày**, năm 2024 là năm nhuận).
- **Lộ trình phân chia thời gian dự kiến (sẽ kiểm tra lại ở Task 05–07):**
  - **Warmup cho Lag/Rolling 28 ngày:** `2023-01-01` → `2023-01-28` (`28` ngày).
  - **Tập Supervised sau warmup:** `2023-01-29` → `2024-12-31` (**`703` dòng**).
  - **Training ban đầu:** `2023-01-29` → `2024-08-13` (`563` ngày, ~18,5 tháng).
  - **Validation (5 Expanding Folds × 14 ngày):** `2024-08-14` → `2024-10-22` (`70` ngày).
  - **Final Test Holdout (5 Rolling-Origin Windows × 14 ngày):** `2024-10-23` → `2024-12-31` (`70` ngày, bao gồm cả giai đoạn thường và cao điểm cuối năm).

---

## 3. Cấu trúc các bảng dữ liệu và Schema

Không tạo bất kỳ thông tin cá nhân khách hàng nào (không `customer_name`, `email`, `phone`, `address`). Dữ liệu thô mô phỏng tại `data/synthetic/raw/` gồm 3 bảng quan hệ:

### 3.1. `synthetic_products.csv` (`120` dòng)
| Cột | Kiểu dữ liệu | Mô tả |
| :--- | :--- | :--- |
| `product_id` | `str` | Khóa chính sản phẩm (`SYN_PROD_0001` .. `SYN_PROD_0120`) |
| `category` | `str` | Tên danh mục thuộc 6 nhóm ngành hàng |
| `unit_price` | `int64` | Đơn giá niêm yết (số nguyên `VND`, bội số `1,000`) |
| `is_premium` | `int64` | Cờ sản phẩm giá trị cao (`0/1`) |

### 3.2. `synthetic_orders.csv` (cấp đơn hàng)
| Cột | Kiểu dữ liệu | Mô tả |
| :--- | :--- | :--- |
| `order_id` | `str` | Khóa chính đơn hàng (`SYN_ORD_0000001` ..) |
| `order_date` | `str` | Ngày đặt hàng (`YYYY-MM-DD`, liên tục `2023-01-01`..`2024-12-31`) |
| `order_status` | `str` | Trạng thái đơn (`delivered`, `canceled`, `processing`, `shipped`) |
| `payment_status` | `str` | Trạng thái thanh toán (`paid`, `refunded`, `pending`, `failed`) |
| `is_promo_period` | `int64` | Cờ chiến dịch khuyến mãi theo lịch giả lập (`0/1`, chỉ dùng cho profiling/EDA) |

### 3.3. `synthetic_order_items.csv` (cấp chi tiết dòng sản phẩm trong đơn)
| Cột | Kiểu dữ liệu | Mô tả |
| :--- | :--- | :--- |
| `order_id` | `str` | Khóa ngoại tham chiếu `synthetic_orders.order_id` |
| `order_item_seq` | `int64` | Thứ tự dòng sản phẩm trong đơn (`1, 2, ...`; `(order_id, order_item_seq)` là khóa tổ hợp duy nhất) |
| `product_id` | `str` | Khóa ngoại tham chiếu `synthetic_products.product_id` |
| `category` | `str` | Danh mục sản phẩm |
| `quantity` | `int64` | Số lượng sản phẩm (`1`–`5`, đa số `1`–`2`) |
| `unit_price` | `int64` | Đơn giá sản phẩm tại thời điểm đặt (số nguyên `VND`) |
| `discount_amount` | `int64` | Giá trị giảm giá trên dòng sản phẩm (số nguyên `VND`, luôn thỏa `0 <= discount_amount < quantity * unit_price`) |

*(Lưu ý: Bảng chi tiết có thể xuất thêm view gộp `synthetic_transactions.csv` phục vụ đối chiếu nhanh với đầy đủ 9 trường yêu cầu: `order_id`, `order_date`, `product_id`, `category`, `quantity`, `unit_price`, `discount_amount`, `order_status`, `payment_status`.)*

---

## 4. Quy tắc tính doanh thu mục tiêu (`daily_delivered_revenue`)

- **Biến mục tiêu:** `daily_delivered_revenue` (`int64`, `VND`)
- **Điều kiện lọc:** Chỉ các đơn hàng có `order_status == "delivered"` (và `payment_status == "paid"` tương ứng nhất quán).
- **Công thức tổng hợp theo `order_date` $d$:**

$$\text{daily\_delivered\_revenue}[d] = \sum_{i \in \text{DeliveredItems}(d)} \big(\text{quantity}_i \times \text{unit\_price}_i - \text{discount\_amount}_i\big)$$

- **Các thành phần bị loại trừ:**
  - Không tính đơn `canceled`, `processing`, `shipped`.
  - Không cộng phí vận chuyển / freight / thuế ngoài hàng hóa.
- **Lưu ý quy ước nghiên cứu:** Đây là **chỉ tiêu mô phỏng được xác định hồi cứu** (tổng giá trị hàng hóa sau giảm giá của các đơn `delivered` được gán theo ngày đặt hàng `order_date`). Trạng thái `delivered` không nhất thiết được biết tại thời điểm đặt hàng; **không** mô tả đây là doanh thu kế toán hoặc doanh thu thực tế có thể quan sát ngay tại thời điểm dự báo.

---

## 5. Quy luật phát sinh dữ liệu và các giả định định lượng

Không phát sinh chuỗi doanh thu bằng dãy số ngẫu nhiên độc lập; toàn bộ giao dịch được mô phỏng từ mức đơn hàng đến từng item với sự tương tác của 7 thành phần:

1. **Xu hướng dài hạn (Long-term Trend):**
   - Tăng trưởng dần theo hàm phi tuyến chậm dần (logistic/saturating growth) từ mức nền `1.00x` đầu năm 2023 lên khoảng `1.52x` cuối năm 2024 (phản ánh giai đoạn mở rộng rồi tiệm cận ổn định, tránh đường thẳng hoàn hảo).
2. **Chu kỳ tuần (Weekly Pattern):**
   - Hệ số lưu lượng theo thứ: Thứ 2 (`1.06`), Thứ 3 (`1.04`), Thứ 4 (`1.03`), Thứ 5 (`1.05`), Thứ 6 (`1.12`), Thứ 7 (`0.84`), Chủ Nhật (`0.86`).
   - Giá trị giỏ hàng trung bình vào cuối tuần hơi thấp hơn đầu tuần (~`-4%`) do tỷ trọng các mặt hàng giá thấp tăng nhẹ.
3. **Biến động theo tháng & mùa vụ (Monthly / Seasonal Variation):**
   - Sóng mùa vụ năm nhẹ (`±12%`): thấp điểm vào Tháng 1–2 sau Tết (`~0.88x–0.92x`), tăng nhẹ giữa năm (`~1.02x–1.05x`), cao điểm Q4 Tháng 11–12 (`~1.12x–1.22x`).
   - Hiệu ứng đầu/giữa tháng nhẹ (`+6%` quanh ngày 1–5 và 15–17).
4. **Chiến dịch khuyến mãi (Promotion Effects & Post-Promo Hangover):**
   - Chiến dịch định kỳ: các ngày đôi (`3/3`, `6/6`, `9/9`, `10/10`, `11/11` kéo dài 3 ngày, `12/12` kéo dài 3 ngày), Black Friday giả lập (tuần cuối tháng 11, 4 ngày) và các đợt Flash Sale cuối tháng (2 ngày/quý).
   - Tác động: lưu lượng đơn tăng `1.30x`–`1.85x`, tỷ lệ giảm giá trung bình tăng từ nền `2%–4%` lên `10%–22%` (capped tối đa `45%` giá trị dòng hàng), đồng thời có hiện tượng **hụt cầu nhẹ sau khuyến mãi** (`-8%` đến `-12%` trong 2–3 ngày ngay sau đợt sale lớn).
5. **Nhiễu thị trường có tự tương quan (AR(1) Market Noise + Overdispersion):**
   - Cú sốc cầu ẩn theo thời gian: $z_d = 0.45 \cdot z_{d-1} + \eta_d$ với $\eta_d \sim \mathcal{N}(0, 0.09^2)$ tạo quán tính biến động tự nhiên giữa các ngày liên tiếp.
   - Số lượng đơn hàng ngày $N_d \sim \text{NegativeBinomial}$ quanh mức kỳ vọng $\lambda_d$ (hệ số phân tán $\theta \approx 35$) để tạo phương sai thực tế cao hơn Poisson.
6. **Đột biến doanh thu ngẫu nhiên (Occasional Revenue Spikes):**
   - Xác suất nhỏ (~`1.5%` số ngày) phát sinh 1–3 đơn mua sỉ / doanh nghiệp nhỏ hoặc đơn hàng giá trị cao (số lượng `3–5`, chọn SKU `is_premium == 1`), tạo các điểm ngoại lai hợp lý (tương đồng với các ngày cao điểm thực tế trong thương mại điện tử).
7. **Hành vi hủy đơn và trạng thái xử lý (Order Cancellation & Status Behavior):**
   - Tỷ lệ trạng thái nền: `delivered` (`~93.5%`), `canceled` (`~4.5%`), `shipped` (`~1.2%`), `processing` (`~0.8%`).
   - Trong ngày khuyến mãi lớn, tỷ lệ `canceled` tăng thêm `+2%`–`+3%` (phản ánh hủy đơn/quá tải thực tế).
   - Nhất quán thanh toán: `delivered` → `paid`; `canceled` → `refunded` (`70%`) hoặc `failed` (`30%`); `shipped`/`processing` → `paid` (`85%`) hoặc `pending` (`15%`).

---

## 6. Random Seed và quy tắc kiểm tra hợp lệ (Validation Rules)

- **Random seed cố định:** `RANDOM_SEED = 42` (`numpy.random.default_rng(42)`). Chạy lại cùng `config.json` phải tái lập chính xác `100%` từng dòng của tất cả các bảng.
- **Không phụ thuộc API bên ngoài:** Chạy hoàn toàn offline bằng `numpy` và `pandas`.
- **Các quy tắc kiểm tra tự động trong `generate_synthetic_data.py`:**
  1. Không có `NaN` / `inf` ở các cột khóa, ngày, số lượng, đơn giá, giảm giá.
  2. `product_id` trong `products`, `order_id` trong `orders`, `(order_id, order_item_seq)` trong `order_items` đều duy nhất `100%`.
  3. Khớp toàn vẹn khóa ngoại `order_items.order_id -> orders.order_id` và `order_items.product_id -> products.product_id` (`100%`).
  4. `quantity >= 1`, `unit_price > 0`, `0 <= discount_amount < quantity * unit_price`.
  5. Mọi ngày trong `2023-01-01`..`2024-12-31` (`731` ngày) đều xuất hiện liên tục trong `daily_delivered_revenue.csv`.
  6. Tổng `daily_delivered_revenue` khớp tuyệt đối với tổng `(quantity * unit_price - discount_amount)` tính từ các dòng `order_items` thuộc đơn `delivered` (sai số `< 1e-6`).
  7. Mức biến thiên mục tiêu (`CV`) và độ nhiễu đủ thách thức để mô hình dự báo không đạt sai số giả tạo gần bằng `0`.

---

## 7. Giới hạn của dữ liệu mô phỏng

1. **Dữ liệu giả lập không thay thế dữ liệu thực tế:** Các quy luật (xu hướng, chu kỳ tuần, khuyến mãi, AR(1), hủy đơn) phản ánh giả định thiết kế nghiên cứu chứ không phải hành vi khách hàng thực của một sàn cụ thể.
2. **Không khẳng định tổng quát hóa vận hành:** Kết quả mô hình trên dữ liệu mô phỏng dùng để chứng minh phương pháp luận xây dựng pipeline, kiểm soát leakage và so sánh thuật toán trong phạm vi nghiên cứu; chưa đủ cơ sở khẳng định hiệu năng khi áp dụng trực tiếp vào dữ liệu kinh doanh thật của doanh nghiệp.
3. **Biến khuyến mãi và kiểm soát rò rỉ dữ liệu (`is_promo_period` & recursive forecasting):** `is_promo_period` chỉ dùng cho profiling/EDA nếu không nằm trong tập feature đã thống nhất; tuyệt đối không sử dụng thông tin khuyến mãi tương lai chưa biết tại forecast origin, giữ nguyên nguyên tắc recursive forecasting (không sử dụng target thực tế của các ngày tương lai trong cùng cửa sổ dự báo) và thực hiện lại các leakage tests trên dữ liệu Synthetic.
