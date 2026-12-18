# Báo cáo Huấn luyện và Đánh giá Mô hình (Model Evaluation Report) — Task 06

**Đề tài:** Nghiên cứu và ứng dụng các mô hình học máy trong dự báo doanh thu thương mại điện tử  
**Dữ liệu:** NovaCommerce V2 (`1,785` mẫu supervised, `47` features, `14` outputs)  
**Notebook nguồn:** [notebooks/06_model_training_evaluation.ipynb](file:///D:/Filehoc/beehexa/olist-revenue-forecasting/notebooks/06_model_training_evaluation.ipynb)  
**Kết quả:** `results/model_evaluation/*` và `reports/model_evaluation/01..07_*.png`

*(Quy ước định dạng: giá trị VND trình bày theo **triệu VND (`M`)** làm tròn 2 chữ số thập phân; tỷ lệ `%` làm tròn 2 chữ số thập phân. Dữ liệu số chính xác gốc được lưu tại `results/model_evaluation/*.csv`.)*

---

## 1. Kết quả Lựa chọn Siêu tham số trên Validation (`26` Expanding Folds, `364` ngày năm 2024)

Chỉ sử dụng Validation MAE làm tiêu chí chọn cấu hình (Grid Search `45` cấu hình cho 3 họ ML, không chạm tập Test):

| Mô hình | Siêu tham số được chọn | Val MAE (M VND) | Val RMSE (M VND) | Val MAPE (%) | Tổng Train Time (s) |
|---|---|---:|---:|---:|---:|
| **XGBoost Regressor** | `n_estimators=100, max_depth=2, lr=0.08, subsample=0.8, colsample=0.8, reg_lambda=5.0` | **57.13M** | **75.14M** | 22.51% | 24.00 |
| **Random Forest Regressor** | `n_estimators=200, max_depth=12, min_samples_split=6, min_samples_leaf=2, max_features='sqrt'` | 57.82M | 75.83M | **22.50%** | 5.92 |
| **Ridge Regression** | `alpha=10.0` (với `StandardScaler` fit theo từng fold) | 59.48M | 77.29M | 23.18% | 0.11 |
| Seasonal Naive Forecast | Chu kỳ 7 ngày gần nhất | 75.37M | 97.90M | 31.11% | 0.00 |
| Naive Forecast | Lặp lại $y_t$ | 81.22M | 104.46M | 36.51% | 0.00 |

---

## 2. Kết quả Đánh giá Độc lập trên Tập Test (`26` Rolling Windows, `364` ngày năm 2025)

| Mô hình | n_predictions | Test MAE (M VND) | Test RMSE (M VND) | Test MAPE (%) | Fold MAE Std (M VND) | Test Train Time (s) |
|---|---:|---:|---:|---:|---:|---:|
| **XGBoost Regressor** | 364 | **68.33M** | **93.03M** | **22.99%** | 24.32M | 27.14 |
| **Ridge Regression** | 364 | 71.65M | 98.11M | 24.00% | 26.01M | 0.13 |
| **Random Forest Regressor** | 364 | 72.39M | 97.33M | 23.94% | 24.71M | 6.80 |
| Seasonal Naive Forecast | 364 | 96.34M | 130.75M | 34.43% | 38.44M | 0.00 |
| Naive Forecast | 364 | 100.56M | 129.05M | 35.41% | 36.23M | 0.00 |

**Tổng kết Task 06:** Cả 3 mô hình ML đều cải thiện đáng kể so với hai baseline (`24.85%–32.05%` MAE). `XGBoost Regressor` đứng #1 về MAE điểm trên cả Validation (`57.13M`) và Test (`68.33M`), trong khi `Ridge Regression` vươn lên #2 theo MAE trước `Random Forest`. *(Xem phân tích ý nghĩa thống kê chi tiết tại Task 07.)*
