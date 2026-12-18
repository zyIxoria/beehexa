# E-Commerce Revenue Forecasting Using Machine Learning (NovaCommerce V2)

## 1. Giới thiệu nghiên cứu

Dự án triển khai quy trình khoa học dữ liệu và học máy hoàn chỉnh cho đề tài:

> **"Nghiên cứu và ứng dụng các mô hình học máy trong dự báo doanh thu thương mại điện tử."**

- **Bài toán:** Dự báo chuỗi thời gian theo ngày (Daily Time Series Forecasting) theo chiến lược **Direct Multi-Output Forecasting** cho **`14` ngày liên tiếp** (`forecast_horizon = 14`, tần suất `D`).
- **Bộ dữ liệu duy nhất:** **NovaCommerce V2 (Synthetic Dataset)** — dữ liệu thương mại điện tử Việt Nam giả định trong **5 năm liên tục (`2021-01-01` đến `2025-12-31`, `1,826` ngày)**, đơn vị `VND` (`int64`), tái lập bằng `random_seed = 42`.
- **Tuyên bố minh bạch:** Toàn bộ dữ liệu là **dữ liệu mô phỏng** thiết kế với sự hỗ trợ của AI và phát sinh bằng Python ([src/data/generate_synthetic_data.py](file:///D:/Filehoc/beehexa/olist-revenue-forecasting/src/data/generate_synthetic_data.py)), **không** phải dữ liệu giao dịch thực tế hay dữ liệu nội bộ của công ty Beehexa.

---

## 2. Cơ chế Dữ liệu NovaCommerce V2 & Định nghĩa Target

### Quy mô dữ liệu đã kiểm định
- `data/synthetic/raw/synthetic_products.csv`: `120` SKU thuộc `6` ngành hàng.
- `data/synthetic/raw/synthetic_orders.csv`: `349,574` đơn hàng (`delivered`: `325,316`, `canceled`: `17,168`, `shipped`: `4,282`, `processing`: `2,808`).
- `data/synthetic/raw/synthetic_order_items.csv`: `566,239` dòng sản phẩm.
- `data/synthetic/processed/daily_delivered_revenue.csv`: `1,826` ngày liên tục, tổng doanh thu `436,376,558,000 VND` (`436,376.56M VND`), trung bình `238.98M VND/ngày`, CV `39.88%`, `0` ngày doanh thu bằng `0`.
- `data/synthetic/features/supervised_features.csv`: **`1,785` mẫu × `62` cột** (`47` đặc trưng, `14` cột mục tiêu `target_horizon_01..14`, `forecast_origin` từ `2021-01-28` đến `2025-12-17`).

### Định nghĩa biến mục tiêu (`daily_delivered_revenue`)

$$\text{daily\_delivered\_revenue}[d] = \sum_{i \in \text{ValidItems}(d)} \big(\text{quantity}_i \times \text{unit\_price}_i - \text{discount\_amount}_i\big)$$

Chỉ tổng hợp các đơn hàng thỏa mãn đồng thời `order_status == "delivered"` và `payment_status == "paid"`, gán hồi cứu theo `order_date`, **không** bao gồm phí vận chuyển và **không** phải doanh thu kế toán ghi nhận tại thời điểm đặt đơn.

---

## 3. Phân tách Thời gian & Kết quả Thực nghiệm Chính (V2)

*(Quy ước trình bày báo cáo: mọi giá trị sai số VND hiển thị theo đơn vị **triệu VND (`M`)** làm tròn 2 chữ số thập phân và tỷ lệ `%` làm tròn 2 chữ số thập phân; các tệp CSV trong `results/` lưu toàn bộ độ chính xác gốc.)*

- **Warm-up 28 ngày:** `2021-01-01` → `2021-01-28`.
- **Training ban đầu (Fold 1, purged 14 ngày):** `2021-01-28` → `2023-12-20` (`1,057` mẫu).
- **Validation (`26` Expanding Folds × `14` ngày):** `2024-01-04` → `2025-01-01` (`364` ngày trọn năm 2024).
- **Test Holdout (`26` Rolling-Origin Windows × `14` ngày):** `2025-01-02` → `2025-12-31` (`364` ngày trọn năm 2025).

| Mô hình | Val MAE (M VND) | Test MAE (M VND) | Test RMSE (M VND) | Test MAPE (%) | Test sMAPE (%) |
|---|---:|---:|---:|---:|---:|
| **XGBoost Regressor** | **57.13M** | **68.33M** | **93.03M** | **22.99%** | **21.75%** |
| **Ridge Regression** | 59.48M | 71.65M | 98.11M | 24.00% | 22.77% |
| **Random Forest Regressor** | 57.82M | 72.39M | 97.33M | 23.94% | 23.05% |
| Seasonal Naive Forecast | 75.37M | 96.34M | 130.75M | 34.43% | 29.91% |
| Naive Forecast | 81.22M | 100.56M | 129.05M | 35.41% | 33.56% |

*(Chi tiết phân tích lỗi, giải thích mô hình, giới hạn kiểm định thống kê xem tại [reports/model_analysis/final_research_conclusion.md](reports/model_analysis/final_research_conclusion.md), và báo cáo tổng kết toàn dự án tại [reports/final_project_report.md](reports/final_project_report.md).)*

---

## 4. Cấu trúc Thư mục Dự án

```text
olist-revenue-forecasting/
├── data/synthetic/                     # raw/, processed/, features/ (NovaCommerce V2, ignored)
├── notebooks/
│   ├── 01_problem_definition.ipynb
│   ├── 02_data_understanding.ipynb
│   ├── 03_data_cleaning_validation.ipynb
│   ├── 04_eda_time_series_diagnostics.ipynb
│   ├── 05_feature_engineering.ipynb
│   ├── 06_model_training_evaluation.ipynb
│   └── 07_error_analysis_model_interpretation.ipynb
├── app/                                # Ứng dụng Streamlit (main.py, config.py, pages/, services/, components/, utils/)
├── models/production/                  # Packaged .joblib production artifacts & manifest (gitignored)
├── src/
│   ├── data/                           # generate_synthetic_data.py, validate_synthetic_data.py
│   ├── features/                       # build_features.py
│   ├── models/                         # train_models.py, package_production_models.py
│   ├── evaluation/                     # metrics.py, error_analysis.py
│   └── forecasting/                    # recursive.py
├── results/
│   ├── model_evaluation/               # Predictions, metrics, grid search & model configs (V2)
│   └── model_analysis/                 # 11 bảng phân tích lỗi, permutation importance & thống kê (V2)
├── reports/                            # Báo cáo nghiên cứu, final_project_report.md, deployment_guide.md & biểu đồ
├── tests/                              # 6 test modules (44 unit, leakage & Streamlit smoke tests)
├── config.json                         # Cấu hình NovaCommerce V2 (active)
├── requirements.txt
└── README.md
```

---

## 5. Hướng dẫn Chạy kiểm tra & Ứng dụng Streamlit (Windows PowerShell)

### 5.1. Tái lập dữ liệu & Chạy toàn bộ kiểm thử
```powershell
cd olist-revenue-forecasting
.\.venv\Scripts\python.exe -m src.data.generate_synthetic_data --config config.json
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

### 5.2. Đóng gói mô hình & Khởi chạy Ứng dụng Dự báo (Task 09)
```powershell
cd olist-revenue-forecasting
.\.venv\Scripts\python.exe -m src.models.package_production_models
.\.venv\Scripts\python.exe -m streamlit run app/main.py
```

- Mở trình duyệt tại `http://localhost:8501` (gồm 5 trang: `Overview Dashboard`, `Revenue Forecast`, `Model Evaluation`, `Error Analysis`, `About & Methodology`).
- Chi tiết cài đặt, vận hành và giới hạn xem tại [reports/deployment_guide.md](reports/deployment_guide.md).
