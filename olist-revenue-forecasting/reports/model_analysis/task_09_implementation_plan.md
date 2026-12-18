# Kế hoạch Triển khai Task 09 — Forecasting Application & Final Report (NovaCommerce V2)

**Đề tài:** Nghiên cứu và ứng dụng các mô hình học máy trong dự báo doanh thu thương mại điện tử  
**Dữ liệu:** NovaCommerce V2 (`2021-01-01` đến `2025-12-31`, `1,826` ngày, `random_seed = 42`)  
**Cơ sở:** Kết quả Audit toàn bộ repository trước khi triển khai Task 09.

---

## 1. Kết quả Audit Repository Trước Triển khai

### 1.1. Các artifacts hiện có & khả năng tái sử dụng
1. **Cấu hình & Metadata:**
   - `config.json`: Khóa tham số `horizon = 14`, `target_column = daily_delivered_revenue`, `random_seed = 42`, `temporal_split` (`26` Validation folds năm 2024 + `26` Test windows năm 2025).
   - `data/synthetic/features/feature_metadata.json`: Khóa danh sách và đúng thứ tự **`47` input features** và **`14` target columns** (`target_horizon_01..14`).
   - `results/model_evaluation/model_configurations.json`: Lưu siêu tham số được chọn từ Validation cho `Ridge Regression` (`alpha=10.0`, trong `Pipeline(StandardScaler, Ridge)`), `Random Forest Regressor` (`n_estimators=200, max_depth=12, min_samples_split=6, min_samples_leaf=2, max_features='sqrt'`), và `XGBoost Regressor` (`MultiOutputRegressor` 14 estimators, `n_estimators=100, max_depth=2, learning_rate=0.08, subsample=0.8, colsample_bytree=0.8, reg_lambda=5.0`).
2. **Mã nguồn pipeline tái sử dụng trực tiếp:**
   - `src/features/build_features.py`: Các hàm `build_origin_calendar_features`, `build_future_horizon_calendar_features`, `build_direct_lag_features`, `build_direct_rolling_features`, `build_trend_momentum_features`, `get_purged_train_mask`.
   - `src/models/train_models.py`: Hàm `build_estimator()` (đóng gói sẵn `Pipeline(StandardScaler, Ridge)` cho Ridge, multi-output cho RF và `MultiOutputRegressor` cho XGBoost).
3. **Kết quả nghiên cứu đóng băng phục vụ hiển thị (read-only):**
   - `data/synthetic/raw/synthetic_{products,orders,order_items}.csv`, `data/synthetic/processed/daily_delivered_revenue.csv`, `data/synthetic/features/supervised_features.csv`.
   - `results/model_evaluation/*` (Metrics, Predictions, Grid Search Validation & Test).
   - `results/model_analysis/*` (`11` bảng CSV bao gồm Permutation Importance 3 mô hình và Holm-Bonferroni) & `reports/model_analysis/*.png` (`14` biểu đồ).

### 1.2. Các phần còn thiếu cần bổ sung
1. **Model Artifacts cho Production Inference:** Thư mục `models/` hiện **trống** (Task 06 chỉ lưu `model_configurations.json` và predictions đánh giá, chưa lưu binary `.joblib`). Cần xây dựng module đóng gói `src/models/package_production_models.py` huấn luyện lại theo đúng siêu tham số đã chọn từ Validation trên toàn bộ `1,785` mẫu supervised (`forecast_origin` `2021-01-28..2025-12-17`, mục tiêu kết thúc `2025-12-31`), lưu tách biệt vào `models/production/` kèm `production_manifest.json` (tuyệt đối không ghi đè `results/model_evaluation/`).
2. **Feature Builder cho Inference tại `forecast_origin = 2025-12-31`:** `build_direct_supervised_dataset(..., drop_incomplete=True)` loại bỏ 14 ngày cuối (`2025-12-18..2025-12-31`) do chưa có `target_horizon_01..14`. Cần hàm `build_inference_features_for_origin()` trong module inference tái sử dụng đúng 5 hàm con của `src/features/build_features.py` trên lát cắt `date <= forecast_origin`, giữ nguyên `47` cột đúng thứ tự và kiểm tra khớp `atol <= 1e-12` với `supervised_features.csv` trên các gốc lịch sử.
3. **Ứng dụng Streamlit (`app/`):** Chưa có mã nguồn ứng dụng web.
4. **Kiểm thử & Tài liệu cuối:** Cần bổ sung `tests/test_forecasting_app.py`, `reports/deployment_guide.md`, `reports/final_project_report.md`, `reports/model_analysis/task_09_completion_report.md` và cập nhật `README.md`.

---

## 2. Kiến trúc Ứng dụng Đề xuất (`app/`)

- **Mô hình mặc định (Validation selection):** **`XGBoost Regressor`** (Val MAE `57.13M` đứng #1; Test MAE `68.33M` đứng #1), đồng thời hỗ trợ chuyển đổi/so sánh **`Ridge Regression`** (Val `59.48M`, Test `71.65M`, lưu ý `p_holm = 0.1187` chưa đủ chứng minh vượt trội thống kê) và **`Random Forest Regressor`** (Val `57.82M`, Test `72.39M`).
- **Cấu trúc module:**
  - `app/config.py`: Hằng số đường dẫn, định dạng VND, quy ước hiển thị, thông báo nghiệp vụ hồi cứu & metadata phiên bản.
  - `app/utils/formatting.py`: Định dạng tiền tệ VND / triệu VND, chuẩn hóa tải dữ liệu/ảnh an toàn.
  - `app/services/data_service.py`: Đọc dữ liệu NovaCommerce V2, kết quả đóng băng Task 06–08 (`results/model_evaluation/`, `results/model_analysis/`).
  - `app/services/inference_service.py`: Nạp artifact từ `models/production/`, kiểm tra schema 47 features, tạo vector đầu vào không rò rỉ tại `forecast_origin` (mặc định `2025-12-31` → dự báo `2026-01-01..2026-01-14`), trả về DataFrame 14 ngày & xuất CSV theo schema chuẩn 7 cột (`forecast_origin`, `forecast_date`, `horizon`, `model_name`, `predicted_revenue_vnd`, `target_name`, `model_version`).
  - `app/components/charts.py` & `app/components/notices.py`: Biểu đồ Plotly tương tác (lịch sử + dự báo 14 ngày, doanh thu tháng/năm, so sánh mô hình) và banner cảnh báo target hồi cứu / giới hạn nghiên cứu.
  - `app/pages/`: 5 module trang (`01_overview.py`, `02_forecast.py`, `03_evaluation.py`, `04_error_analysis.py`, `05_about.py`) điều hướng thống nhất qua `app/main.py` (`st.sidebar` navigation).

---

## 3. Rủi ro Leakage, Deployment & Biện pháp Kiểm soát

1. **Rủi ro rò rỉ dữ liệu tương lai tại `forecast_origin`:** Nếu người dùng chọn `forecast_origin < 2025-12-31`, dữ liệu lịch sử sau `origin` có thể lọt vào tính `lag`/`rolling` hoặc `production model` (đã học đến mục tiêu `2025-12-31`) sẽ đánh giá in-sample.
   - *Kiểm soát:* Hàm `build_inference_features_for_origin()` **chỉ** nhận slice `date <= forecast_origin`; đồng thời trên Trang 2, các mốc hậu huấn luyện (`2025-12-18 .. 2025-12-31`, mặc định `2025-12-31`) dùng artifact `models/production/` hoàn toàn ngoài mẫu, còn nếu người dùng chọn mốc lịch sử `<= 2025-12-17` thì app dùng dự đoán out-of-sample từ kết quả Task 06 hoặc refit purged (`origin - 14d`) thay vì dùng artifact production in-sample, tuyệt đối không gắn `actual_revenue` cho ngày `> 2025-12-31`.
2. **Rủi ro sai lệch thứ tự feature / scaler:**
   - *Kiểm soát:* `production_manifest.json` khóa cứng danh sách `47` tên cột theo đúng thứ tự của `feature_metadata.json`; `Ridge Regression` được lưu dưới dạng `Pipeline(StandardScaler, Ridge)` đã fit trọn vẹn trên tập train; kiểm tra assertion khi load và inference.
3. **Rủi ro thiếu artifact hoặc hỏng tệp `.joblib`:**
   - *Kiểm soát:* Giao diện bắt ngoại lệ rõ ràng, hướng dẫn chạy lệnh `python -m src.models.package_production_models`, có unit test riêng cho trường hợp thiếu artifact.
4. **Bảo vệ dữ liệu & kết quả Task 06–08:**
   - Kiểm tra SHA-256 trước và sau triển khai trên toàn bộ `data/synthetic/` và `results/model_evaluation/`.
