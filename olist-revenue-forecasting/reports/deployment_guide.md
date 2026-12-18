# Hướng dẫn Cài đặt & Vận hành Ứng dụng Dự báo (Deployment Guide) — NovaCommerce V2

**Ứng dụng:** NovaCommerce V2 Revenue Forecasting Dashboard (`app/main.py`)  
**Phiên bản:** `1.0.0` (`2026-12-18`)  
**Mục tiêu:** Dự báo `daily_delivered_revenue` trong `14` ngày tiếp theo (`h = 1..14`) và trình bày toàn bộ kết quả nghiên cứu từ bộ dữ liệu mô phỏng NovaCommerce V2.

---

## 1. Yêu cầu Hệ thống & Cài đặt Môi trường (Windows PowerShell)

1. Di chuyển vào thư mục gốc project:
   ```powershell
   cd D:\Filehoc\beehexa\olist-revenue-forecasting
   ```
2. Kích hoạt môi trường ảo `.venv` và đảm bảo đầy đủ thư viện (trong đó có `streamlit>=1.32.0`, `plotly>=5.20.0`, `scikit-learn>=1.4.0`, `xgboost>=2.0.0`, `joblib>=1.3.0`):
   ```powershell
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```
3. Đảm bảo dữ liệu NovaCommerce V2 đã tồn tại tại `data/synthetic/` (nếu chưa có, chạy lại bộ sinh dữ liệu tái lập với seed cố định `42`):
   ```powershell
   .\.venv\Scripts\python.exe -m src.data.generate_synthetic_data --config config.json
   ```

---

## 2. Đóng gói Production Model Artifacts

Các tệp binary `.joblib` được tách riêng khỏi kết quả đánh giá nghiên cứu `results/model_evaluation/` và lưu tại `models/production/`:

```powershell
.\.venv\Scripts\python.exe -m src.models.package_production_models
```

Lệnh này thực hiện:
- Đọc siêu tham số đóng băng đã chọn qua Validation (`results/model_evaluation/model_configurations.json`) và đúng thứ tự `47` đặc trưng (`data/synthetic/features/feature_metadata.json`).
- Huấn luyện lại `XGBoost Regressor` (mặc định theo Validation #1), `Ridge Regression` (dạng `Pipeline(StandardScaler, Ridge)`), và `Random Forest Regressor` trên toàn bộ `1,785` mẫu supervised (`forecast_origin` `2021-01-28` đến `2025-12-17`, mục tiêu tới `2025-12-31`).
- Xuất:
  - `models/production/xgboost_regressor.joblib`
  - `models/production/ridge_regression.joblib`
  - `models/production/random_forest_regressor.joblib`
  - `models/production/production_manifest.json`

---

## 3. Khởi chạy Ứng dụng Streamlit

```powershell
.\.venv\Scripts\python.exe -m streamlit run app/main.py
```

Mở trình duyệt tại địa chỉ mặc định `http://localhost:8501`. Sử dụng menu **Điều hướng trang** bên thanh trái (`sidebar`) để chuyển giữa 5 trang:

1. **1. Overview Dashboard:** Tổng quan quy mô `1,826` ngày (`436,376.56M VND`), `349,574` orders, `566,239` order items, `120` SKU, chuỗi thời gian hằng ngày và biểu đồ theo tháng/năm.
2. **2. Revenue Forecast:**
   - Chọn **Forecast Origin** (mặc định `2025-12-31` để dự báo `2026-01-01` → `2026-01-14`; chỉ mở khóa các gốc hậu huấn luyện `>= 2025-12-18` để bảo đảm không đánh giá in-sample).
   - Chọn mô hình (`XGBoost Regressor` mặc định, `Ridge Regression`, hoặc `Random Forest Regressor`) và tùy chọn so sánh cả 3 mô hình trên cùng biểu đồ Plotly.
   - Nhấn **Thực hiện dự báo 14 ngày** để xem KPI tổng/trung bình/đỉnh/đáy, biểu đồ lịch sử + dự báo, bảng 14 ngày chi tiết và tải CSV theo schema 7 cột (`forecast_origin`, `forecast_date`, `horizon`, `model_name`, `predicted_revenue_vnd`, `target_name`, `model_version`).
3. **3. Model Evaluation:** Hiển thị nguyên trạng kết quả Validation 2024 và Test Holdout 2025 đã đóng băng từ Task 06 (`MAE`, `RMSE`, `MAPE`, `sMAPE`, `ME`), kèm giải thích thống kê cặp `XGBoost` vs `Ridge`.
4. **4. Error Analysis:** Hiển thị phân tích lỗi Task 07 & Task 08 theo window, horizon, thứ trong tuần, `Promo` vs `Non-Promo`, `Permutation Feature Importance` 3 mô hình, `Residual Diagnostics` và kiểm định `Holm-Bonferroni`.
5. **5. About & Methodology:** Tóm tắt đề tài, định nghĩa target hồi cứu, thiết kế `temporal_split` và 4 giới hạn nghiên cứu công khai.

---

## 4. Kiểm thử Ứng dụng & Xử lý Sự cố

- Chạy toàn bộ bộ kiểm thử (bao gồm unit tests & Streamlit smoke test cho cả 5 trang):
  ```powershell
  .\.venv\Scripts\python.exe -m unittest discover -s tests -v
  ```
- **Lỗi thiếu artifact (`Không thể nạp model artifact`):** Chạy lại `.\.venv\Scripts\python.exe -m src.models.package_production_models` rồi tải lại trang.
- **Lưu ý nghiệp vụ:** Dự báo phản ánh chỉ tiêu hồi cứu `daily_delivered_revenue` trên dữ liệu mô phỏng NovaCommerce V2 (`random_seed = 42`), **không** phải doanh thu kế toán và **không** phải dữ liệu giao dịch thực tế của doanh nghiệp Beehexa.
