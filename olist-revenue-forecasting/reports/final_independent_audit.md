# Báo cáo Kiểm toán Độc lập Cuối cùng (Final Independent Audit) — NovaCommerce V2

**Đối tượng kiểm toán:** Toàn bộ pipeline nghiên cứu Task 01–07 trên NovaCommerce Dataset V2 (`D:\Filehoc\beehexa\olist-revenue-forecasting`)  
**Phương pháp kiểm toán:** Kiểm tra trực tiếp từ dữ liệu thô (`synthetic_*.csv`), chuỗi mục tiêu (`daily_delivered_revenue.csv`), tập đặc trưng (`supervised_features.csv`), mã nguồn (`src/`), predictions thô (`results/model_evaluation/*.csv`), bảng phân tích (`results/model_analysis/*.csv`), 7 notebook (`notebooks/*.ipynb`) và bộ báo cáo (`reports/**/*.md`), **không** mặc định tin theo các báo cáo completion trước đó và **không** chỉnh sửa dữ liệu hay metric Task 06 để làm đẹp kết quả.  
**Trạng thái hiện tại:** **ĐÃ HOÀN TẤT HẬU KIỂM (POST-CLEANUP RESOLVED)** — Đã xử lý đầy đủ `W1–W4`, chạy lại notebook bị ảnh hưởng (`02`, `04`, `07`), kiểm tra tính nhất quán và vượt qua `37/37` unit tests.

---

## 1. Phạm vi Kiểm tra

Kiểm toán bao phủ 6 trụ cột kỹ thuật và khoa học:
1. **Data Audit:** Định dạng, tính đầy đủ, khóa chính/khóa ngoại, quy tắc nghiệp vụ và đối soát mục tiêu từ giao dịch thô.
2. **Leakage Audit:** Từng nhóm đặc trưng (`47` cột), hướng dịch chuyển `lag`/`rolling`, tính tất định của `future_calendar`, loại trừ `is_promo_period`, ranh giới `purge 14 ngày` và quy trình `fit` `StandardScaler`.
3. **Experimental Audit:** Phân tách `Validation`/`Test`, quy trình chọn siêu tham số, tính công bằng của baseline và xác minh nguồn gốc mô hình từ V2.
4. **Metrics Audit:** Tính lại độc lập `MAE`, `RMSE`, `MAPE`, `sMAPE`, `ME` từ prediction thô, chuẩn hóa quy tắc hiển thị thống nhất (`triệu VND (M)` với `2` chữ số thập phân, `%` với `2` chữ số thập phân) trên toàn bộ README và báo cáo Markdown trong khi giữ nguyên độ chính xác gốc trong CSV.
5. **Statistical & Interpretation Audit:** Kiểm tra giả định i.i.d., phụ thuộc thời gian giữa `26` windows, trình bày song song `Moving-Block Bootstrap 95% CI` và `Window-Cluster Bootstrap 95% CI` + `Wilcoxon n=26`, và làm rõ phạm vi Phương án A cho Permutation Importance.
6. **Report & Visual Audit:** Mở rộng phân tích/biểu đồ trong Notebook `02` & `04` ra đủ 5 năm (`2021–2025`), chuẩn hóa tên file ảnh Test 2025 (`05_actual_vs_predicted_2025_detail.png`), kiểm tra toàn bộ liên kết cục bộ và xác nhận không còn tàn dư dữ liệu/kết quả V1.

---

## 2. Kết quả Tổng hợp theo Từng Hạng mục (Sau Final Cleanup)

| Hạng mục | Các kiểm tra đã thực hiện trực tiếp | Trạng thái | Ghi chú trọng tâm |
|---|---|---|---|
| **1. Data Audit** | Đếm dòng/cột 4 bảng V2; kiểm tra `null`, `dup PK`, `FK orphans`, miền giá trị `qty/price/discount`; đối chiếu lịch `1,826` ngày `2021-01-01..2025-12-31`; tái tổng hợp độc lập `orders(delivered & paid) JOIN order_items` | **PASS** | `120` SKU, `349,574` orders, `566,239` items, `1,826` ngày; đối soát `max_abs_diff = 0 VND`; tổng đối soát nguyên `436,376,558,000 VND` (`436,376.56M VND`). |
| **2. Leakage Audit** | Kiểm tra `feature_metadata.json` (`47` features, `0` promo/target); kiểm tra `lag_1`, `lag_7`, `roll_mean_7`, `future_calendar`, `target_horizon_01..14`; xác minh `overlap(Val, Test target) = 0`; đối chiếu `get_purged_train_mask` trên `26+26` mốc; kiểm tra `Pipeline(StandardScaler, Ridge)` | **PASS** | Test Window 1 max train target = `2025-01-01 < 2025-01-02`; `0` rò rỉ tương lai hoặc `is_promo_period` vào tập đầu vào; `24/24` kiểm thử rò rỉ đạt. |
| **3. Experimental Audit** | Đối chiếu cấu hình thắng cuộc `validation_grid_search.csv` với `model_configurations.json`; kiểm chứng `Naive` & `Seasonal Naive` trên `26` Test windows; đối chiếu prediction Task 06 nguyên trạng | **PASS** | Siêu tham số được chọn thuần từ `Val MAE`; `results/model_evaluation/*` không bị chỉnh sửa trong quá trình cleanup. |
| **4. Metrics Audit** | Tính lại `MAE`, `RMSE`, `MAPE`, `sMAPE`, `ME` từ `validation_predictions.csv` và `test_predictions.csv`; đối chiếu chuẩn hóa đơn vị `M VND` (2 chữ số thập phân) và `%` (2 chữ số thập phân) across `README.md` và `reports/` | **PASS** *(W2 RESOLVED)* | Khớp `< 1e-4` với toàn bộ CSV gốc; loại bỏ hoàn toàn các giá trị làm tròn thiếu nhất quán (`68,328,760`, `93,032,410`, `71,651,030`, `100,556,100`). |
| **5. Statistical & Interpretation Audit** | Kiểm tra `Moving-Block Bootstrap 95% CI` + `Window-Cluster Bootstrap 95% CI` (`_window_cluster_bootstrap_diff`) + `Wilcoxon n=26` + diễn giải `Option A` cho `extract_rf_feature_importance()` | **PASS (Disclosed)** *(W4 RESOLVED)* | Minh bạch đầy đủ cả 2 phương pháp Bootstrap CI, Wilcoxon `p = 0.0594` của `XGBoost vs Ridge` và phạm vi mô hình cố định của Permutation Importance; không khẳng định vượt trội tuyệt đối khi bằng chứng còn ranh giới. |
| **6. Report, Notebook & Visual Audit** | Mở rộng phân tích 5 năm `2021–2025` trong `NB02`/`NB04`, chuẩn hóa tên file `05_actual_vs_predicted_2025_detail.png`, chạy lại `NB02`/`NB04`/`NB07`, quét toàn bộ links & chuỗi cũ | **PASS** *(W1, W3 RESOLVED)* | `0` broken links across `20` liên kết; `0` tàn dư V1 hoặc chuỗi `2023 vs 2024` / `q4_detail`; toàn bộ ảnh mới khớp dữ liệu 5 năm V2. |

---

## 3. Đối chiếu Metrics Trực tiếp từ Prediction Files (`results/model_evaluation/`)

### 3.1. Validation (`n = 364` ngày, `26` expanding folds `2024-01-04..2025-01-01`)

| Mô hình | MAE (`M VND` / gốc) | RMSE (`M VND` / gốc) | MAPE | sMAPE | ME (`M VND` / gốc) | Khớp `validation_summary.csv` |
|---|---:|---:|---:|---:|---:|---|
| **XGBoost Regressor** | **57.13M** (`57,132,413.49`) | **75.14M** (`75,141,011.18`) | 22.51% | 21.58% | -12.21M (`-12,207,326.11`) | Khớp (`diff < 1e-4`) |
| **Random Forest Regressor** | 57.82M (`57,815,947.10`) | 75.83M (`75,826,053.31`) | **22.50%** | 21.94% | -16.43M (`-16,425,226.74`) | Khớp (`diff < 1e-4`) |
| **Ridge Regression** | 59.48M (`59,477,875.67`) | 77.29M (`77,288,944.41`) | 23.18% | 22.42% | -13.78M (`-13,775,619.92`) | Khớp (`diff < 1e-4`) |
| Seasonal Naive Forecast | 75.37M (`75,365,697.80`) | 97.90M (`97,903,422.01`) | 31.11% | 28.70% | -1.95M (`-1,954,642.86`) | Khớp (`diff < 1e-4`) |
| Naive Forecast | 81.22M (`81,215,494.51`) | 104.46M (`104,460,563.28`) | 36.51% | 29.96% | +10.57M (`+10,567,598.90`) | Khớp (`diff < 1e-4`) |

### 3.2. Test Holdout (`n = 364` ngày, `26` rolling windows `2025-01-02..2025-12-31`)

| Mô hình | MAE (`M VND` / gốc) | RMSE (`M VND` / gốc) | MAPE | sMAPE | ME (`M VND` / gốc) | Khớp CSV Task 06 & 07 |
|---|---:|---:|---:|---:|---:|---|
| **XGBoost Regressor** | **68.33M** (`68,328,762.29`) | **93.03M** (`93,032,414.99`) | **22.99%** | **21.75%** | -17.99M (`-17,988,125.93`) | Khớp (`diff < 1e-4`) |
| **Ridge Regression** | 71.65M (`71,651,033.19`) | 98.11M (`98,108,936.30`) | 24.00% | 22.77% | -20.46M (`-20,457,635.19`) | Khớp (`diff < 1e-4`) |
| **Random Forest Regressor** | 72.39M (`72,393,620.19`) | 97.33M (`97,328,283.84`) | 23.94% | 23.05% | -25.25M (`-25,248,989.04`) | Khớp (`diff < 1e-4`) |
| Seasonal Naive Forecast | 96.34M (`96,337,857.14`) | 130.75M (`130,750,240.83`) | 34.43% | 29.91% | +1.56M (`+1,555,994.51`) | Khớp (`diff < 1e-4`) |
| Naive Forecast | 100.56M (`100,556,131.87`) | 129.05M (`129,051,367.27`) | 35.41% | 33.56% | -20.33M (`-20,331,230.77`) | Khớp (`diff < 1e-4`) |

---

## 4. Chi tiết Khắc phục Các Vấn đề W1–W4 & Phạm vi Công khai Bắt buộc

Không còn lỗi `CRITICAL` / `HIGH` / `W1–W3` tồn đọng:

1. **[W1 — RESOLVED] Mở rộng phân tích EDA & mô tả theo đủ 5 năm `2021–2025`:**
   - Đã cập nhật `notebooks/02_data_understanding.ipynb` (`cell[16]`) và `notebooks/04_eda_time_series_diagnostics.ipynb` (`cells [3, 4, 5, 6, 8, 13, 14]`) để tham số hóa đầy đủ 5 năm `2021–2025` và chạy lại toàn bộ hai notebook (`exit 0`).
   - Hai biểu đồ `reports/eda/03_monthly_quarterly_trend.png` và `reports/eda/04_seasonality_patterns.png` đã được tái sinh với đủ 5 năm (`2021:+318,636`, `2022:+39,562`, `2023:+287,356`, `2024:+313,633`, `2025:+288,953` VND/ngày; `Th11–12 = 297.47M` vs `Th1–2 = 211.67M`, tỷ lệ `1.41x`).
   - Cập nhật đồng bộ `reports/data_understanding_report.md` và `reports/eda_time_series_report.md`.

2. **[W2 — RESOLVED] Chuẩn hóa định dạng metrics trên toàn bộ tài liệu Markdown:**
   - Áp dụng thống nhất quy tắc: **triệu VND (`M`) với `2` chữ số thập phân** và **tỷ lệ phần trăm (`%`) với `2` chữ số thập phân** trên toàn bộ `README.md` và `reports/**/*.md` (giữ nguyên độ chính xác `float`/`int64` trong các file CSV/JSON và bảo toàn nguyên gốc các giá trị đối soát nguyên như `436,376,558,000 VND` = `436,376.56M VND`).
   - Loại bỏ toàn bộ số liệu làm tròn thiếu nhất quán từ hiển thị scientific notation (`68,328,760`, `93,032,410`, `71,651,030`, `100,556,100`).

3. **[W3 — RESOLVED] Chuẩn hóa tên tệp biểu đồ Test 2025 và liên kết Markdown:**
   - Xóa `reports/model_analysis/05_actual_vs_predicted_q4_detail.png`, cập nhật `notebooks/07_error_analysis_model_interpretation.ipynb` (`cell[10]`) và chạy lại để sinh `reports/model_analysis/05_actual_vs_predicted_2025_detail.png` (`250,442` bytes).
   - Cập nhật toàn bộ tham chiếu trong `README.md` và `reports/model_analysis/*.md`; kiểm tra tự động xác nhận `0` chuỗi `q4_detail` và `0` broken links across `20` liên kết cục bộ.

4. **[W4 — RESOLVED (Methodological Disclosures)] Làm rõ Permutation Importance & Kiểm định Thống kê:**
   - **Permutation Importance (Phương án A — Mô hình cố định):** Giữ nguyên cơ chế của `extract_rf_feature_importance()` (huấn luyện một mô hình Random Forest cố định trước năm `2024` và đánh giá permutation trên tập Validation `2024`). Đã bổ sung giải thích rõ trong mã nguồn `src/evaluation/error_analysis.py`, `notebooks/07_error_analysis_model_interpretation.ipynb` (`cell[11]`), `reports/model_analysis/model_interpretation_report.md` và `reports/model_analysis/final_research_conclusion.md` rằng đây là chẩn đoán cấu trúc phụ thuộc nội tại của một mô hình cố định trên năm 2024 (trong đó `time_idx` tiệm cận `0` do bão hòa lá biên vượt `[0..1056]`), **không** đại diện cho độ ổn định feature importance trung bình qua `26` expanding folds.
   - **Statistical Interpretation (`XGBoost vs Ridge`):** Đã bổ sung hàm `_window_cluster_bootstrap_diff()` trong `src/evaluation/error_analysis.py`, xuất thêm `cluster_boot_95ci_low_VND` & `cluster_boot_95ci_high_VND` vào `results/model_analysis/baseline_improvement.csv`, cập nhật `notebooks/07_error_analysis_model_interpretation.ipynb` (`cells [16, 17]`) và toàn bộ báo cáo phân tích để trình bày song song **Moving-Block Bootstrap 95% CI**, **Window-Cluster Bootstrap 95% CI** và **Window Wilcoxon (`n=26`)** cùng với giải thích giả định của từng phương pháp:
     - `XGBoost` thắng `Naive` (`diff = -32.23M`, `Wilcoxon n=26 p = 3.28e-06`), `Seasonal Naive` (`diff = -28.01M`, `p = 1.49e-07`) và `Random Forest` (`diff = -4.06M`, `p = 0.0061`) vững chắc trên cả ba thước đo khối (`Moving-Block CI`, `Cluster CI`, `Wilcoxon n=26`).
     - Riêng cặp **`XGBoost vs Ridge`** (`MAE 68.33M` vs `71.65M`, chênh lệch `-3.32M` hoặc `+4.86%` nghiêng về XGBoost; XGBoost thắng `18/26` windows) có `Wilcoxon n=26 p = 0.0594 > 0.05`, `Moving-Block 95% CI = [-5.69M, +0.27M]` (chứa `0`) và `Window-Cluster 95% CI = [-6.46M, -0.31M]` (không chứa `0` do không giữ phụ thuộc chuỗi giữa các khối 14 ngày liên tiếp và đánh giá trực tiếp phương sai theo unit `n=26`). Do đó, kết luận nghiên cứu được chuẩn hóa ở mức **lợi thế thực nghiệm nhất quán nhưng bằng chứng thống kê còn ở ranh giới**, không tuyên bố XGBoost vượt trội thống kê tuyệt đối trước Ridge.

---

## 5. Xác minh Hậu Hiệu chỉnh (Post-Cleanup Verification)

- **Chạy lại Notebook (end-to-end `nbconvert --execute --inplace`, kernel `olist-forecast`):**
  - `notebooks/02_data_understanding.ipynb` — Exit `0`
  - `notebooks/04_eda_time_series_diagnostics.ipynb` — Exit `0`
  - `notebooks/07_error_analysis_model_interpretation.ipynb` — Exit `0`
  - *(Ghi chú: `NB01`, `NB03`, `NB05`, `NB06` không thay đổi nội dung kỹ thuật và artifacts `data/synthetic/*` + `results/model_evaluation/*` được bảo toàn nguyên vẹn.)*
- **Kiểm tra tính nhất quán (`verify_cleanup.py`):** Exit `0` — `0` broken local links across `20` links, `0` chuỗi `q4_detail`/`2023 vs 2024`, `0` tham chiếu Olist ngoài metadata `kernelspec` (`olist-forecast`) và tên thư mục workspace.
- **Bộ kiểm thử tự động (`python -m unittest discover -s tests -v`):** **`37/37` tests PASS (`OK`, Exit `0`)**, bao gồm `test_synthetic_data.py`, `test_validation.py`, `test_features_direct.py`, `test_training_evaluation.py` và `test_model_analysis.py` (đã cập nhật kiểm tra hai cột `cluster_boot_95ci_*`).

---

## 6. Kết luận Mức độ Sẵn sàng của Nghiên cứu

1. **Tính toàn vẹn cốt lõi (Data, Target, Leakage, Temporal Split, Metrics):** **PASS (0 lỗi CRITICAL / HIGH).**
2. **Chất lượng trình bày, biểu đồ và thống kê (`W1–W4`):** **RESOLVED & VERIFIED.**
3. **Trạng thái cuối cùng:** Dự án nghiên cứu **READY** (đủ điều kiện đóng gói, nghiệm thu và nộp báo cáo chính thức trên **NovaCommerce Dataset V2**).
