# Báo cáo Khảo sát và Hiểu dữ liệu (Data Understanding Report) — Task 02

**Đề tài:** Nghiên cứu và ứng dụng các mô hình học máy trong dự báo doanh thu thương mại điện tử  
**Dữ liệu:** Synthetic / Simulated — **NovaCommerce V2** (`2021-01-01` đến `2025-12-31`, `1,826` ngày liên tục, `random_seed = 42`)  
**Notebook nguồn:** [notebooks/02_data_understanding.ipynb](file:///D:/Filehoc/beehexa/olist-revenue-forecasting/notebooks/02_data_understanding.ipynb)  
**Biểu đồ:** `reports/data_understanding/01..05_*.png`

---

## 1. Quy mô và Chất lượng Dữ liệu

| Bảng dữ liệu | Số dòng | Số cột | Missing values | Trùng khóa chính | Vi phạm miền giá trị |
|---|---:|---:|---:|---:|---:|
| `synthetic_products.csv` | 120 | 4 | 0 | 0 | 0 |
| `synthetic_orders.csv` | 349,574 | 5 | 0 | 0 | 0 |
| `synthetic_order_items.csv` | 566,239 | 7 | 0 | 0 | 0 |
| `daily_delivered_revenue.csv` | 1,826 | 4 | 0 | 0 | 0 |

- **Trạng thái đơn hàng:** `delivered`: `325,316` (`93.06%`), `canceled`: `17,168` (`4.91%`), `shipped`: `4,282` (`1.22%`), `processing`: `2,808` (`0.80%`).
- **Trạng thái thanh toán:** `paid`: `331,332`, `refunded`: `11,949`, `failed`: `5,219`, `pending`: `1,074`. Có `6,013` đơn `shipped`/`processing` đã `paid` bị loại đúng quy tắc khỏi target `daily_delivered_revenue`.
- **Số ngày khuyến mãi (`is_promo_period = 1`):** `155 / 1,826` ngày (`8.49%`).

---

## 2. Thống kê Mô tả Chuỗi `daily_delivered_revenue` & Quy mô Hàng năm

- **Tổng doanh thu 5 năm:** `436,376,558,000 VND` (`436,376.56M VND`, `0` ngày doanh thu bằng `0`).
- **Trung bình ngày:** `238.98M VND` | **Trung vị:** `224.25M VND` | **Độ lệch chuẩn:** `95.31M VND` (`CV = 39.88%`).
- **Min:** `45.23M VND` (`2021-02-13`, Mùng 2 Tết Tân Sửu) | **Max:** `913.56M VND` (`2025-11-12`, cao điểm 11.11).
- **Phân phối:** `Skewness = 1.0279`, `Kurtosis = 2.3402`; `Q1 = 171.00M`, `Q3 = 291.94M`, `IQR = 120.95M`; có `30` ngày vượt ngưỡng trên `473.36M VND` (đều là ngày khuyến mãi hoặc đơn sỉ hợp lệ).

| Năm | Số ngày | Doanh thu TB/ngày (M VND) | Số đơn TB/ngày | Tổng doanh thu năm (M VND) | Nhận xét chế độ |
|---:|---:|---:|---:|---:|---|
| 2021 | 365 | 193.14M | 155.25 | 70,495.14M | Tăng trưởng nhanh đầu kỳ + nghẽn Q3 |
| 2022 | 365 | 197.05M | 152.96 | 71,922.68M | Suy giảm lưu lượng đơn & đáy Q3 hậu mở cửa |
| 2023 | 365 | 215.92M | 162.39 | 78,809.28M | Ổn định và phục hồi |
| 2024 | 366 | 268.21M | 194.97 | 98,166.47M | Mở rộng ổn định (năm nhuận) |
| 2025 | 365 | 320.50M | 225.18 | 116,982.99M | Vùng trưởng thành, chững nhẹ nửa cuối năm |
