# Báo cáo Kiểm tra & Hoàn tất Chuyển đổi sang NovaCommerce Dataset V2

**Trạng thái:** Hoàn tất toàn bộ Giai đoạn 1–6 và xử lý triệt để các điểm W1–W4 từ kiểm toán độc lập. NovaCommerce Dataset V2 (`2021-01-01` đến `2025-12-31`, `1,826` ngày) hiện là nguồn dữ liệu duy nhất trong project.

*(Quy ước trình bày: các chỉ số sai số VND làm tròn theo triệu VND `M` với 2 chữ số thập phân; tệp CSV gốc giữ nguyên độ chính xác đầy đủ.)*

---

## 1. Xác minh Sinh dữ liệu & Kiểm định Toàn vẹn V2

- **Cấu hình hiệu lực:** `config.json` (`random_seed = 42`, `2021-01-01` đến `2025-12-31`).
- **Quy mô phát sinh thực tế (`data/synthetic/`):**
  - `120` sản phẩm (`synthetic_products.csv`), `349,574` đơn hàng (`synthetic_orders.csv`), `566,239` dòng sản phẩm (`synthetic_order_items.csv`).
  - `1,826` ngày liên tục (`daily_delivered_revenue.csv`, `0` ngày thiếu/trùng/doanh thu `0`), tổng doanh thu `436,376,558,000 VND` (`436,376.56M VND`).
  - Diễn biến đa chế độ: mở rộng 2021 (`193.14M/ngày`, `155.25` đơn/ngày), suy giảm lưu lượng đơn năm 2022 (`152.96` đơn/ngày), phục hồi 2023 (`215.92M`), tăng trưởng 2024 (`268.21M`) và chững nhẹ cuối 2025 (`320.50M`).
- **Kiểm định:** `validate_schema`, `validate_business_rules`, `validate_referential_integrity`, `reconcile_daily_target` (`0 VND diff` trên `1,826` ngày) và `validate_temporal_integrity` đều đạt **PASS**.

## 2. Xác minh Pipeline & Thực thi End-to-End 7 Notebooks

Toàn bộ `7` notebook (`01_problem_definition.ipynb` đến `07_error_analysis_model_interpretation.ipynb`) đã được cập nhật cho V2 (bao gồm đầy đủ phân tích 5 năm `2021–2025` tại Notebook 02 & 04) và chạy lại từ đầu đến cuối bằng `jupyter nbconvert --execute --inplace`:
- Tập supervised: `1,785` mẫu × `62` cột (`47` features, `14` targets), không chứa `is_promo_period`.
- Validation (`26` folds, `2024-01-04..2025-01-01`, `364` ngày) & Test (`26` windows, `2025-01-02..2025-12-31`, `364` ngày):
  - `XGBoost Regressor`: Val MAE `57.13M` (#1), Test MAE **`68.33M`** (#1), RMSE `93.03M`, MAPE `22.99%`, sMAPE `21.75%`.
  - `Ridge Regression`: Val MAE `59.48M` (#3), Test MAE `71.65M` (#2), RMSE `98.11M`, MAPE `24.00%`, sMAPE `22.77%`.
  - `Random Forest Regressor`: Val MAE `57.82M` (#2), Test MAE `72.39M` (#3), RMSE `97.33M`, MAPE `23.94%`, sMAPE `23.05%`.
  - `Seasonal Naive Forecast`: Test MAE `96.34M` (#4), RMSE `130.75M`, MAPE `34.43%`, sMAPE `29.91%`.
  - `Naive Forecast`: Test MAE `100.56M` (#5), RMSE `129.05M`, MAPE `35.41%`, sMAPE `33.56%`.

## 3. Xác minh Loại bỏ Hoàn toàn Phiên bản Cũ

- Đã xóa sạch toàn bộ dữ liệu cũ, kết quả `results/`, biểu đồ, báo cáo lỗi thời, cấu hình tạm và không để lại thư mục `old`, `backup`, `archive`, `legacy` hay bản lưu cũ.
- Bộ kiểm thử tự động `tests/` (`37` tests qua 5 file) chạy thông qua 100%.
