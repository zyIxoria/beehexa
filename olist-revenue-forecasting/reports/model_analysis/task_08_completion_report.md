# Báo cáo Hoàn thành Task 08 — Model Interpretation & Analysis (NovaCommerce V2)

**Đề tài:** Nghiên cứu và ứng dụng các mô hình học máy trong dự báo doanh thu thương mại điện tử  
**Dữ liệu:** NovaCommerce V2 (`2021-01-01` đến `2025-12-31`, `1,826` ngày, `random_seed = 42`)  
**Cơ sở thực hiện:** Hoàn thiện toàn bộ khoảng trống thực sự được xác định tại [reports/task08_gap_analysis.md](file:///D:/Filehoc/beehexa/olist-revenue-forecasting/reports/task08_gap_analysis.md) trên nền tảng các phân tích Task 07 đã nghiệm thu.

---

## 1. Mục tiêu Task 08

Bổ sung và đóng dấu nghiệm thu các hạng mục còn thiếu của **Model Interpretation & Analysis** mà **không** huấn luyện lại mô hình Test, **không** thay đổi dữ liệu NovaCommerce V2 và **không** chỉnh sửa predictions hay metrics đánh giá của Task 06/07:

1. Tính **Permutation Importance thống nhất** trên cùng tập Validation 2024 và cùng thang đo `MAE Increase` cho cả **3 họ mô hình ML** (`Ridge Regression`, `Random Forest Regressor`, `XGBoost Regressor`).
2. Bổ sung **Residual Diagnostics** (`Residual vs Predicted`, `Residual Distribution`, `Residual ACF` chuẩn hóa theo origin) cho `XGBoost` và `Ridge` từ predictions Test đã lưu.
3. Kiểm kê các phép kiểm định trong `baseline_improvement.csv` và áp dụng **Holm-Bonferroni** đúng họ giả thuyết ở cấp độ window.
4. Đồng bộ báo cáo, notebook, unit tests và xác minh checksum bất biến.

---

## 2. Các Nội dung Đã Thực hiện & Tệp Kết quả Tương ứng

### 2.1. Permutation Importance thống nhất cho 3 mô hình ML
- **Hàm triển khai:** `extract_all_models_permutation_importance()` trong [src/evaluation/error_analysis.py](file:///D:/Filehoc/beehexa/olist-revenue-forecasting/src/evaluation/error_analysis.py).
- **Thiết kế:** Huấn luyện cố định từng mô hình trên tập tiền Validation (`origin <= 2023-12-20`; `Ridge` dùng `Pipeline(StandardScaler, Ridge)` fit `StandardScaler` chỉ trên tập train), đánh giá suy giảm MAE trên cùng tập gốc Validation 2024 (`n_repeats = 15`, `random_state = 42`, không chạm Test 2025).
- **Kết quả:** [results/model_analysis/permutation_importance_comparison.csv](file:///D:/Filehoc/beehexa/olist-revenue-forecasting/results/model_analysis/permutation_importance_comparison.csv) (`141` dòng = `3` mô hình × `47` đặc trưng) và biểu đồ [13_permutation_importance_all_models.png](file:///D:/Filehoc/beehexa/olist-revenue-forecasting/reports/model_analysis/13_permutation_importance_all_models.png).
- **Phát hiện chính:** Khi hoán đổi đơn biến trên cùng thang đo MAE, các đặc trưng lịch không thay thế được nhau (`origin_is_weekend`, `origin_day_of_week`, `sin/cos`, `origin_week_of_year`) dẫn đầu cả 3 mô hình (`+6.23M` ở Ridge, `+3.38M` ở XGBoost, `+1.41M` ở RF), bổ sung góc nhìn quan trọng bên cạnh impurity/gain nội tại (nơi `rolling_features` cộng tuyến chia sẻ tầm quan trọng). Các bảng `ridge_coefficients_by_horizon.csv`, `random_forest_feature_importance.csv` và `xgboost_feature_importance.csv` cũ được giữ nguyên.

### 2.2. Residual Diagnostics trên Test 2025 (`XGBoost` vs `Ridge`)
- **Hàm triển khai:** `compute_test_residual_acf()` trong [src/evaluation/error_analysis.py](file:///D:/Filehoc/beehexa/olist-revenue-forecasting/src/evaluation/error_analysis.py).
- **Thiết kế & Định nghĩa chuỗi quan sát:**
  - `Residual vs Predicted` & `Residual Distribution`: `n = 364` ngày Test (`signed_error = predicted - actual`), phân biệt `Non-Promo` (`333` ngày) và `Promo` (`31` ngày).
  - `Residual ACF`: chỉ lấy cố định chân trời **`h = 1`** theo **`26` forecast origin không chồng lấn** (cách đều `14` ngày từ `2025-01-01` đến `2025-12-17`), **không** nối chuỗi 364 điểm hỗn hợp `h=1..14` qua biên rolling window.
- **Kết quả:** Biểu đồ [14_residual_diagnostics_test.png](file:///D:/Filehoc/beehexa/olist-revenue-forecasting/reports/model_analysis/14_residual_diagnostics_test.png). Cả `XGBoost` (`ME = -17.99M`, `Skew = -0.9280`) và `Ridge` (`ME = -20.46M`, `Skew = -0.9861`) đều có đuôi lệch trái do `31` ngày Promo chưa biết trước; ở `h = 1`, **`0/8` lag (`14d..112d`)** vượt ngưỡng Bartlett 95% (`±0.384`).
- **Ràng buộc:** Không dùng residual diagnostics để chọn lại mô hình hoặc điều chỉnh siêu tham số sau Test.

### 2.3. Hiệu chỉnh Đa kiểm định Holm-Bonferroni (`baseline_improvement.csv`)
- **Hàm triển khai:** `_holm_bonferroni()` trong [src/evaluation/error_analysis.py](file:///D:/Filehoc/beehexa/olist-revenue-forecasting/src/evaluation/error_analysis.py).
- **Định nghĩa họ giả thuyết:** Chỉ hiệu chỉnh trên `unit_wilcoxon_p` ($n = 26$ khối không chồng lấn), tách riêng 3 họ theo `split` (`Validation_vs_Baselines` $m=6$, `Test_vs_Baselines` $m=6$, `Test_Pairwise_ML` $m=3$); không trộn p-value cấp ngày (`n=364`) và không gộp Validation với Test.
- **Kết quả:** Xuất thêm cột `holm_family` và `unit_wilcoxon_p_holm` trong [results/model_analysis/baseline_improvement.csv](file:///D:/Filehoc/beehexa/olist-revenue-forecasting/results/model_analysis/baseline_improvement.csv). Toàn bộ so sánh với baselines giữ $p_{\text{holm}} \le 7.02\times 10^{-5}$; `XGBoost vs RF` đạt $p_{\text{holm}} = 0.0184 < 0.05$; còn `Ridge vs XGBoost` có $p_{\text{holm}} = 0.1187$ (tăng từ `0.0594`), củng cố kết luận chưa đủ bằng chứng thống kê cho sự vượt trội tuyệt đối của `XGBoost` trước `Ridge`.

### 2.4. Đồng bộ Notebook, Báo cáo & Kiểm thử
- **Notebook:** Chạy lại end-to-end [notebooks/07_error_analysis_model_interpretation.ipynb](file:///D:/Filehoc/beehexa/olist-revenue-forecasting/notebooks/07_error_analysis_model_interpretation.ipynb) (`Exit 0`, `11` bảng CSV & `14` biểu đồ PNG).
- **Báo cáo đã cập nhật:** [model_interpretation_report.md](file:///D:/Filehoc/beehexa/olist-revenue-forecasting/reports/model_analysis/model_interpretation_report.md), [model_generalization_analysis.md](file:///D:/Filehoc/beehexa/olist-revenue-forecasting/reports/model_analysis/model_generalization_analysis.md), [final_research_conclusion.md](file:///D:/Filehoc/beehexa/olist-revenue-forecasting/reports/model_analysis/final_research_conclusion.md), [README.md](file:///D:/Filehoc/beehexa/olist-revenue-forecasting/README.md).
- **Kiểm thử:** Bổ sung kiểm thử cho Permutation Importance 3 mô hình, Residual ACF và Holm-Bonferroni trong [tests/test_model_analysis.py](file:///D:/Filehoc/beehexa/olist-revenue-forecasting/tests/test_model_analysis.py).

---

## 3. Phương pháp & Giới hạn Còn Tồn tại

1. **Phương án A cho Permutation Importance:** Đánh giá dựa trên một mô hình cố định tiền Validation (không tính độ ổn định qua 26 expanding folds) và chỉ đo độ nhạy dự báo đơn biến trong điều kiện dữ liệu mô phỏng, **không** mang nghĩa quan hệ nhân quả; `time_idx` bão hòa ở mức `0.00M` trên mô hình cây khi vượt trần tập train.
2. **Giới hạn Residual ACF:** Với `h = 1`, cỡ mẫu chỉ có `n = 26` gốc cách nhau `14` ngày lịch, nên không đo được tự tương quan ngày-kế-ngày (`lag 1 ngày`) và khoảng tin cậy rộng (`±0.384`).
3. **Bản chất dữ liệu & Target:** Toàn bộ nghiên cứu sử dụng dữ liệu mô phỏng NovaCommerce V2 (`random_seed = 42`, không phải dữ liệu doanh nghiệp Beehexa) với biến mục tiêu hồi cứu `daily_delivered_revenue` và không đưa lịch khuyến mãi tương lai vào tập đặc trưng.

---

## 4. Xác nhận Bảo toàn Dữ liệu, Metrics Task 06/07 & Trạng thái Nghiệm thu

- **Checksum SHA-256 trước và sau Task 08:** `17/17` tệp trong `data/synthetic/` và `results/model_evaluation/` cùng `9/9` bảng phân tích đóng băng trong `results/model_analysis/` (bao gồm `test_error_*`, `window_stability_summary`, `ridge_coefficients_by_horizon`, `random_forest_feature_importance`, `xgboost_feature_importance`) **khớp 100%, 0 thay đổi**.

| Hạng mục Task 08 | Trạng thái | Ghi chú kiểm chứng |
|---|---|---|
| 1. Permutation Importance thống nhất (Ridge, RF, XGBoost) | **COMPLETED** | `permutation_importance_comparison.csv` (`141×9`), `13_permutation_importance_all_models.png` |
| 2. Residual Diagnostics (XGBoost & Ridge) | **COMPLETED** | `14_residual_diagnostics_test.png`, ACF `h=1` theo `26` origins |
| 3. Holm-Bonferroni (`unit_wilcoxon_p_holm`) | **COMPLETED** | Áp dụng đúng 3 họ giả thuyết độc lập trong `baseline_improvement.csv` |
| 4. Báo cáo, Notebook, Tests & Checksums | **COMPLETED** | NB07 Exit `0`, toàn bộ `unittest` PASS, checksum `100%` nguyên vẹn |

**Kết luận nghiệm thu:** **Task 08 — COMPLETED.**
