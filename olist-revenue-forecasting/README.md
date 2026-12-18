# E-Commerce Revenue Forecasting Using Machine Learning (Synthetic Dataset)

## 1. Giới thiệu nghiên cứu

Dự án triển khai quy trình nghiên cứu khoa học dữ liệu và học máy cho đề tài:

> **"Nghiên cứu và ứng dụng các mô hình học máy trong dự báo doanh thu thương mại điện tử."**

- **Bài toán:** Dự báo chuỗi thời gian theo ngày (Daily Time Series Forecasting), chuyển hóa thành bài toán học có giám sát (Supervised Regression) trên dữ liệu giao dịch dạng bảng.
- **Mục tiêu dự báo:** Dự báo doanh thu hàng hóa giao thành công và đã thanh toán (`daily_delivered_revenue`) cho **14 ngày liên tiếp** (`forecast_horizon = 14`, tần suất `D`).
- **Đơn vị tiền tệ:** Việt Nam Đồng (`VND`, lưu trữ ở kiểu số nguyên `int64`).
- **Khoảng thời gian mô phỏng:** `2023-01-01` đến `2024-12-31` (`731` ngày liên tục).

---

## 2. Bối cảnh doanh nghiệp mô phỏng & Minh bạch dữ liệu

- **Doanh nghiệp giả định:** **NovaCommerce** — doanh nghiệp bán lẻ thương mại điện tử đa ngành hàng quy mô vừa hoạt động trên thị trường Việt Nam giả định.
- **Tuyên bố minh bạch:** Toàn bộ dữ liệu trong dự án là **dữ liệu mô phỏng (Synthetic Dataset)** được thiết kế với sự hỗ trợ của AI và phát sinh hoàn toàn bằng mã Python (`numpy.random.default_rng(42)`) phục vụ nghiên cứu học thuật. Đây **không** phải dữ liệu giao dịch thực tế hay dữ liệu nội bộ của công ty Beehexa.
- **Cơ chế phát sinh dữ liệu (`src/data/generate_synthetic_data.py`):** Dữ liệu giao dịch được mô phỏng từ cấp đơn hàng và từng dòng sản phẩm qua 7 thành phần tương tác:
  1. Xu hướng tăng trưởng dài hạn dạng logistic bão hòa (`1.00x` → `1.52x`).
  2. Chu kỳ ngày trong tuần (cao điểm Thứ Hai–Thứ Sáu, giảm nhẹ cuối tuần).
  3. Biến động mùa vụ theo tháng và hiệu ứng đầu/giữa tháng.
  4. Chiến dịch khuyến mãi định kỳ (ngày đôi, Flash Sale, `11-11`, Black Friday giả lập, `12-12`) và hiệu ứng hụt cầu sau khuyến mãi.
  5. Nhiễu thị trường tự tương quan `AR(1)` kết hợp phân phối Negative Binomial (Gamma-Poisson).
  6. Đột biến đơn hàng giá trị cao / mua sỉ ngẫu nhiên (`~1.5%` số ngày).
  7. Hành vi hủy đơn và tính nhất quán trạng thái thanh toán (`delivered` ↔ `paid`, `canceled` ↔ `refunded`/`failed`, `shipped`/`processing` ↔ `paid`/`pending`).

*(Chi tiết thiết kế xem tại [reports/synthetic_data_specification.md](reports/synthetic_data_specification.md).)*

---

## 3. Cấu trúc dữ liệu & Định nghĩa Target

### Các bảng dữ liệu chính
- `data/synthetic/raw/synthetic_products.csv`: `120` SKU thuộc `6` ngành hàng (`electronics`, `fashion`, `home_living`, `beauty`, `sports`, `books_stationery`), đơn giá niêm yết `unit_price` (`int64`, bội số `1,000` VND).
- `data/synthetic/raw/synthetic_orders.csv`: `153,702` đơn hàng (`order_id`, `order_date`, `order_status`, `payment_status`, `is_promo_period`). *(Lưu ý: `is_promo_period` chỉ dùng cho profiling/EDA nếu không thuộc tập feature chuẩn.)*
- `data/synthetic/raw/synthetic_order_items.csv`: `237,262` dòng sản phẩm (`order_id`, `order_item_seq`, `product_id`, `category`, `quantity`, `unit_price`, `discount_amount`).
- `data/synthetic/processed/daily_delivered_revenue.csv`: chuỗi thời gian `731` ngày liên tục (`date`, `daily_delivered_revenue`, `daily_order_count`, `daily_item_count`).
- `data/synthetic/features/supervised_features.csv`: tập đặc trưng học có giám sát (sẽ được xây dựng ở Task 05).

### Định nghĩa biến mục tiêu (`daily_delivered_revenue`)

$$\text{daily\_delivered\_revenue}[d] = \sum_{i \in \text{ValidItems}(d)} \big(\text{quantity}_i \times \text{unit\_price}_i - \text{discount\_amount}_i\big)$$

trong đó $\text{ValidItems}(d)$ là tập các dòng sản phẩm thuộc những đơn hàng đặt vào ngày `order_date` $= d$ thỏa mãn **đồng thời**:
- `order_status == "delivered"`
- `payment_status == "paid"`

**Giới hạn diễn giải:**
- Không cộng phí vận chuyển hay các khoản ngoài giá trị hàng hóa.
- Đây là **chỉ tiêu hàng hóa mô phỏng được xác định hồi cứu theo ngày đặt đơn**, **không** phải doanh thu kế toán ghi nhận theo chuẩn mực tài chính và trạng thái giao hàng/thanh toán hoàn tất không nhất thiết quan sát được ngay tại thời điểm đặt hàng.

---

## 4. Pipeline nghiên cứu, Mô hình & Đánh giá

- **Chống rò rỉ dữ liệu & Dự báo đa bước:** Sử dụng chiến lược **Recursive One-step-ahead Forecasting** (`14` ngày); mọi lag features và rolling features đều dùng dữ liệu từ ngày $d-1$ trở về trước (`shift(1)`), tuyệt đối không dùng giá trị mục tiêu tương lai hoặc cờ khuyến mãi chưa biết tại forecast origin.
- **Chiến lược chia dữ liệu theo thời gian (sau 28 ngày warm-up `2023-01-01` → `2023-01-28`):**
  - **Training:** `2023-01-29` → `2024-08-13` (`563` ngày)
  - **Validation:** `2024-08-14` → `2024-10-22` (`70` ngày, `5` expanding folds × `14` ngày)
  - **Final Test Holdout:** `2024-10-23` → `2024-12-31` (`70` ngày, giữ độc lập cho Task 07)
- **Các mô hình dự kiến so sánh:**
  1. `Naive Forecast` (baseline)
  2. `Seasonal Naive Forecast` (chu kỳ 7 ngày baseline)
  3. `Ridge Regression`
  4. `Random Forest Regressor`
  5. `XGBoost Regressor`
- **Chỉ số đánh giá (Metrics):** `MAE` (VND), `RMSE` (VND), và `sMAPE` (%).

---

## 5. Cấu trúc thư mục dự án

```text
olist-revenue-forecasting/
├── data/
│   └── synthetic/
│       ├── raw/                        # synthetic_products.csv, synthetic_orders.csv, synthetic_order_items.csv (ignored)
│       ├── processed/                  # daily_delivered_revenue.csv (ignored)
│       └── features/                   # supervised_features.csv (sẽ tạo ở Task 05, ignored)
├── notebooks/
│   └── 01_problem_definition.ipynb     # Task 01: Xác định bài toán & kiểm tra cấu hình
├── src/
│   ├── data/
│   │   └── generate_synthetic_data.py  # Bộ phát sinh & kiểm tra toàn vẹn dữ liệu mô phỏng
│   ├── features/
│   │   └── build_features.py           # Tạo lag, shifted rolling, calendar & time_idx
│   ├── models/
│   │   └── train_models.py             # Expanding folds, estimator & grid evaluation
│   ├── evaluation/
│   │   └── metrics.py                  # MAE, RMSE, sMAPE
│   └── forecasting/
│       └── recursive.py                # Dự báo cuốn chiếu 14 ngày không leakage
├── models/                             # Thư mục lưu mô hình đã huấn luyện (ignored)
├── reports/
│   ├── synthetic_data_specification.md
│   ├── synthetic_migration_plan.md
│   ├── project_current_state_audit.md
│   └── phase_1_migration_report.md
├── tests/
│   └── test_synthetic_data.py          # Unit tests dữ liệu, folds, features & recursive forecasting
├── config.json                         # Cấu hình nghiên cứu Synthetic (active)
├── requirements.txt
├── README.md
└── .gitignore
```

---

## 6. Hướng dẫn cài đặt và chạy kiểm tra (Windows PowerShell)

1. Di chuyển vào thư mục dự án và kích hoạt môi trường ảo:

   ```powershell
   cd olist-revenue-forecasting
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

2. Cài đặt thư viện phụ thuộc:

   ```powershell
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```

3. Phát sinh dữ liệu mô phỏng (khi cần tái tạo theo `random_seed = 42` trong `config.json`):

   ```powershell
   .\.venv\Scripts\python.exe -m src.data.generate_synthetic_data
   ```

4. Chạy bộ kiểm thử đơn vị (Unit Tests):

   ```powershell
   .\.venv\Scripts\python.exe -m unittest discover -s tests -v
   ```

5. Khởi chạy Jupyter Notebook:

   ```powershell
   jupyter notebook
   ```

---

## 7. Quy trình và Trạng thái các Task (01–07)

- **Phase 1 — Chuyển đổi sang Synthetic-only & Phát sinh dữ liệu:** Completed (`random_seed = 42`, `731` ngày)
- **Task 01 — Problem Definition (`01_problem_definition.ipynb`):** Completed
- **Task 02 — Data Understanding & Profiling:** Not started
- **Task 03 — Data Cleaning & Target Verification:** Not started
- **Task 04 — EDA & Time Series Diagnostics:** Not started
- **Task 05 — Feature Engineering & Supervised Dataset Construction:** Not started
- **Task 06 — Model Training & Temporal Validation:** Not started
- **Task 07 — Final Test Evaluation & 14-day Forecasting:** Not started
