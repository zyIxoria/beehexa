# Báo cáo Đánh giá Hiện trạng & Khoảng trống (Gap Analysis) — Task 08: Model Interpretation & Analysis

**Dự án:** Nghiên cứu và ứng dụng các mô hình học máy trong dự báo doanh thu thương mại điện tử  
**Dữ liệu:** NovaCommerce V2 (`2021-01-01` đến `2025-12-31`, `1,826` ngày, `random_seed = 42`)  
**Mục tiêu kiểm tra:** Đối chiếu toàn bộ mã nguồn, notebook, kết quả phân tích và báo cáo hiện có với phạm vi **Task 08 — Model Interpretation & Analysis** (trong khung lộ trình nghiên cứu 9 Task) để xác định phần đã hoàn tất, phần còn thiếu thực sự và khối lượng công việc tối thiểu để đóng Task 08.

---

## 0. Đối chiếu Cấu trúc Lộ trình Nghiên cứu Thực tế

Qua kiểm tra trực tiếp repository:
- Trong [notebooks/01_problem_definition.ipynb](file:///D:/Filehoc/beehexa/olist-revenue-forecasting/notebooks/01_problem_definition.ipynb) (`cell[06]`), lộ trình hiện đang được đánh số **Task 01–07** (không lưu bảng phân rã 9 Task riêng biệt trong repo; tệp `requirements.txt` chỉ có ghi chú bổ sung `streamlit>=1.32.0` — `"planned for downstream presentation"`).
- Trong thực thi thực tế trên NovaCommerce V2:
  - [notebooks/06_model_training_evaluation.ipynb](file:///D:/Filehoc/beehexa/olist-revenue-forecasting/notebooks/06_model_training_evaluation.ipynb) đã thực hiện **cả** Huấn luyện & Validation (`26` expanding folds, `45` cấu hình Grid Search) **lẫn** Đánh giá Final Holdout Test (`Section 8 & 9`, `26` rolling windows năm 2025).
  - [notebooks/07_error_analysis_model_interpretation.ipynb](file:///D:/Filehoc/beehexa/olist-revenue-forecasting/notebooks/07_error_analysis_model_interpretation.ipynb) (cùng [src/evaluation/error_analysis.py](file:///D:/Filehoc/beehexa/olist-revenue-forecasting/src/evaluation/error_analysis.py), [tests/test_model_analysis.py](file:///D:/Filehoc/beehexa/olist-revenue-forecasting/tests/test_model_analysis.py), `10` bảng CSV tại `results/model_analysis/` và `12` biểu đồ + `5` báo cáo tại `reports/model_analysis/`) đã đảm nhận phần lớn nội dung của cả **Error Analysis** và **Task 08 (Model Interpretation, Statistical Testing, Generalization Analysis & Research Conclusions)**.

Vì vậy, **không cần làm lại từ đầu**. Tuy nhiên, vẫn có một số khoảng trống kỹ thuật và đồng bộ hồ sơ cần xử lý gọn trước khi chính thức đóng Task 08.

---

## 1. Bảng Đối chiếu 7 Nhóm Yêu cầu Task 08

| # | Yêu cầu Task 08 | File & Bằng chứng hiện có | Trạng thái | Nhận xét chi tiết |
|---|---|---|---|---|
| **1** | **Error analysis theo thời gian, rolling window và forecast horizon** | • `src/evaluation/error_analysis.py`: `compute_error_by_group()` (`window`, `weekday`, `promo_status`, `horizon`)<br>• `NB07` cells `[06, 07, 08, 09, 10]`<br>• CSV: `test_error_by_window.csv` (`130×27`), `test_error_by_horizon.csv` (`70×23`), `test_error_by_weekday.csv` (`35×24`), `test_error_by_promo_status.csv` (`10×24`)<br>• PNG: `01_test_error_by_window.png`, `02_test_error_by_weekday.png`, `03_promo_vs_nonpromo_error.png`, `04_test_mae_by_horizon.png`, `05_actual_vs_predicted_2025_detail.png`<br>• Báo cáo: [error_analysis_report.md](file:///D:/Filehoc/beehexa/olist-revenue-forecasting/reports/model_analysis/error_analysis_report.md) | **COMPLETED** | Bao phủ đủ `26` Test windows, `7` thứ trong tuần, `31` Promo vs `333` Non-Promo và `14` chân trời `h=1..14`. *(Lưu ý nhỏ: báo cáo Markdown tóm tắt các mốc tiêu biểu `h=1, 7, 14` và top 10 ngày lỗi lớn của XGBoost; bảng đầy đủ 26 windows nằm trong CSV/`NB07`.)* |
| **2** | **Phân tích residual, bias và xu hướng dự báo cao/thấp** | • `src/evaluation/error_analysis.py`: `enrich_predictions()`, `_summarize_slice()` tính `signed_error = predicted - actual`, `ME`, `MPE`, `MedianAE`, `MaxAE`, `Underpredict_*`, `Overpredict_*`<br>• `NB07` cells `[05, 10]` + `06_underprediction_overprediction.png`<br>• `NB06`: `reports/model_evaluation/06_test_error_distribution.png`<br>• CSV: `test_error_metrics_by_model.csv` (`5×22`)<br>• Báo cáo: [error_analysis_report.md](file:///D:/Filehoc/beehexa/olist-revenue-forecasting/reports/model_analysis/error_analysis_report.md) | **COMPLETED** *(kèm thiếu sót nhẹ)* | Đã định lượng rõ thiên hướng dự báo thiếu (`ME = -17.99M` đến `-25.25M`, dưới `52.47%–58.24%` số ngày, dồn mạnh vào ngày Promo `83.87%–90.32%`). **Thiếu sót nhẹ:** chưa có chẩn đoán chuỗi thời gian của phần dư theo từng horizon (ví dụ ACF phần dư / kiểm định Ljung-Box hoặc kiểm tra heteroscedasticity theo mức doanh thu). |
| **3** | **Permutation Feature Importance và phạm vi diễn giải** | • `src/evaluation/error_analysis.py`: `extract_ridge_coefficients_by_horizon()` (`47×22`), `extract_rf_feature_importance()` (`47×7`, Option A cố định tiền Validation `n_repeats=15`), `extract_xgb_feature_importance()` (`47×22`), `summarize_importance_by_group()`<br>• `NB07` cells `[11, 12, 13]` + `07..10_*.png`<br>• Báo cáo: [model_interpretation_report.md](file:///D:/Filehoc/beehexa/olist-revenue-forecasting/reports/model_analysis/model_interpretation_report.md), [final_independent_audit.md](file:///D:/Filehoc/beehexa/olist-revenue-forecasting/reports/final_independent_audit.md) | **PARTIAL** | **Đã làm:** có hệ số chuẩn hóa `Ridge`, impurity `RF`, gain `XGBoost`, so sánh theo 5 nhóm đặc trưng (`rolling_features` dẫn đầu `41.39%–51.68%`), và `Permutation Importance` trên Validation 2024 cho `RF` theo **Phương án A** (đã công khai rõ phạm vi mô hình cố định và lý do `time_idx` về `0`).<br>**Còn thiếu thực sự:** (a) **Chưa tính Permutation Importance cho `XGBoost Regressor` (mô hình hạng #1) và `Ridge Regression`** trên cùng tập Validation để đối chiếu 3 họ mô hình bằng một thước đo out-of-sample thống nhất; (b) chưa kiểm tra độ ổn định importance qua các expanding folds (`Option B`); (c) chưa có phân tích hiệu ứng phi tuyến cục bộ/biên (như PDP/ICE hoặc SHAP cho 3–5 đặc trưng đầu bảng). |
| **4** | **So sánh XGBoost, Ridge, Random Forest và các baseline** | • `results/model_evaluation/{validation_summary,test_summary}.csv`<br>• `results/model_analysis/{test_error_metrics_by_model,window_stability_summary,baseline_improvement}.csv`<br>• `NB06` & `NB07` + `11_baseline_improvement.png`, `12_validation_vs_test_performance.png`<br>• Báo cáo: [model_evaluation_report.md](file:///D:/Filehoc/beehexa/olist-revenue-forecasting/reports/model_evaluation_report.md), [model_generalization_analysis.md](file:///D:/Filehoc/beehexa/olist-revenue-forecasting/reports/model_analysis/model_generalization_analysis.md) | **COMPLETED** | So sánh đầy đủ 5 mô hình trên Validation 2024 và Test 2025 theo `MAE`, `RMSE`, `MAPE`, `sMAPE`, `ME`, độ phân tán qua `26` windows (`Fold Std`, `Window CV`), đảo thứ hạng `Ridge` vs `RF` (`#3->#2` vs `#2->#3`) và chi phí thời gian train (`0.13s` Ridge vs `27.14s` XGBoost). |
| **5** | **Statistical significance, Wilcoxon và Bootstrap confidence intervals** | • `src/evaluation/error_analysis.py`: `compute_baseline_improvement_and_tests()`, `_moving_block_bootstrap_diff()` (`block_len=14, n_boot=2000`), `_window_cluster_bootstrap_diff()` (`n_boot=5000`)<br>• `NB07` cells `[16, 17]`<br>• CSV: `baseline_improvement.csv` (`15×24`)<br>• Báo cáo: [model_generalization_analysis.md](file:///D:/Filehoc/beehexa/olist-revenue-forecasting/reports/model_analysis/model_generalization_analysis.md) (Mục 2) | **COMPLETED** | Có đầy đủ `paired_t`, `Wilcoxon n=364` (được gắn nhãn unadjusted & cảnh báo vi phạm i.i.d.), `Window Wilcoxon n=26` (`unit_wilcoxon_p`), `Moving-Block Bootstrap 95% CI` và `Window-Cluster Bootstrap 95% CI`. Phân tích trung thực cặp ranh giới `XGBoost vs Ridge` (`p = 0.0594`, Moving-Block `[-0.27M, +5.69M]`, Cluster `[+0.31M, +6.46M]`). *(Ghi chú nhỏ: chưa thêm cột điều chỉnh đa kiểm định Holm-Bonferroni cho `unit_wilcoxon_p`, dù không làm đổi kết luận nào.)* |
| **6** | **Phân tích ưu điểm, hạn chế và trường hợp mô hình hoạt động chưa tốt** | • `src/evaluation/error_analysis.py`: `analyze_q4_extrapolation()`, `test_error_by_promo_status.csv`, `test_error_by_weekday.csv`<br>• `NB07` cells `[08, 14, 15]`<br>• Báo cáo: [error_analysis_report.md](file:///D:/Filehoc/beehexa/olist-revenue-forecasting/reports/model_analysis/error_analysis_report.md), [model_generalization_analysis.md](file:///D:/Filehoc/beehexa/olist-revenue-forecasting/reports/model_analysis/model_generalization_analysis.md), [final_research_conclusion.md](file:///D:/Filehoc/beehexa/olist-revenue-forecasting/reports/model_analysis/final_research_conclusion.md) | **COMPLETED** | Giải thích rõ vì sao sai số tăng `~2.3x` vào ngày Promo (`2025-11-12` sai số `-563.96M`), hiệu ứng dịch lịch Tết Âm lịch (`2025-01-29` dự báo thừa `+237.54M`), vượt ngưỡng trần `77/364` ngày trên Q95 tập train, ưu/nhược điểm từng họ mô hình (`XGBoost`, `Ridge`, `RF`). |
| **7** | **Kết luận nghiên cứu và các giới hạn cần công khai** | • `NB07` cell `[18]`<br>• Báo cáo: [final_research_conclusion.md](file:///D:/Filehoc/beehexa/olist-revenue-forecasting/reports/model_analysis/final_research_conclusion.md), [final_independent_audit.md](file:///D:/Filehoc/beehexa/olist-revenue-forecasting/reports/final_independent_audit.md), [README.md](file:///D:/Filehoc/beehexa/olist-revenue-forecasting/README.md) | **COMPLETED** | Trả lời 7 câu hỏi nghiên cứu và công khai rõ 4 giới hạn: dữ liệu mô phỏng (không phải Beehexa/thực tế), target hồi cứu (`delivered` & `paid`), thiếu promo/âm lịch biết trước, và giới hạn diễn giải nhân quả / Option A / `XGBoost vs Ridge`. |

---

## 2. Những Phần Thực sự Còn Thiếu / Chưa Đồng Bộ

Tổng hợp từ bảng trên, hiện **không có hạng mục `MISSING` hoàn toàn** về nội dung khoa học của Task 08. Các khoảng trống thực tế chỉ gồm **3 điểm cụ thể** (1 điểm kỹ thuật `PARTIAL`, 1 điểm chẩn đoán bổ sung và 1 điểm quản trị tên gọi/tài liệu):

1. **[Technical Gap — Mục 3 `PARTIAL`] Permutation Importance chưa bao phủ `XGBoost` và `Ridge`:**
   - Trong `src/evaluation/error_analysis.py`, `extract_rf_feature_importance()` mới tính permutation importance trên Validation 2024 cho **Random Forest**.
   - **Mô hình tốt nhất là `XGBoost Regressor`** (cũng như **`Ridge Regression`**) hiện chưa có bảng `val_perm_importance_mae` trên cùng tập gốc 2024 (hay đánh giá qua một số mốc expanding đại diện) để so sánh trực tiếp mức suy giảm MAE ngoài mẫu của từng đặc trưng giữa 3 mô hình trên cùng một thang đo `triệu VND`.
   - Đồng thời chưa có biểu đồ hiệu ứng biên / cục bộ (ví dụ **PDP/ICE** hoặc **SHAP summary** cho `XGBoost` trên pre-Test slice) để giải thích hướng tác động phi tuyến của `revenue_roll_mean_28`, `revenue_roll_mean_14`, `origin_day_of_week_sin/cos`.

2. **[Analytical Depth — Mục 2 & 5] Chẩn đoán chuỗi phần dư hậu dự báo & điều chỉnh đa kiểm định:**
   - Chưa có biểu đồ/kiểm tra **Residual Diagnostics** chuẩn cho mô hình thắng cuộc (`XGBoost`) và `Ridge` (ví dụ: `Predicted vs Residual`, `ACF của phần dư tại h=1` trên chuỗi Test để kiểm chứng phần tự tương quan còn sót ngoài ngày Promo/Tết).
   - Chưa ghi nhận cột `unit_wilcoxon_p_holm` (Holm-Bonferroni) cho `9` kiểm định cặp trên Test trong `baseline_improvement.csv` (dù bằng chứng kiểm định thô đã đủ phân tách kết luận).

3. **[Governance / Naming Gap] Lệch đánh số giữa Notebook 07 và Task 08:**
   - Toàn bộ phần Model Interpretation & Statistical Generalization hiện nằm trong `notebooks/07_error_analysis_model_interpretation.ipynb` và `reports/model_analysis/task_07_completion_report.md`, trong khi `notebooks/01_problem_definition.ipynb` chỉ liệt kê `Task 01–07`.
   - Nếu quy chuẩn nộp đề tài bắt buộc theo **lộ trình 9 Task** (trong đó Task 07 = Test Evaluation / Error Analysis, Task 08 = Model Interpretation & Analysis, và Task 09 nếu có = Downstream Dashboard/Tổng kết đóng gói — lưu ý `streamlit` trong `requirements.txt` thuộc Task 09 nếu triển khai, không thuộc Task 08), thì hiện chưa có tài liệu đóng dấu hoặc ánh xạ chính thức `Task 07 -> Task 08`.
   - *(Ghi chú code hygiene nhỏ: hàm `analyze_q4_extrapolation()` trong `src/evaluation/error_analysis.py` vẫn giữ tên `q4` từ thiết kế cũ dù logic bên trong chạy đầy đủ trên cả 26 Validation folds và 26 Test windows.)*

---

## 3. Đề xuất Công việc Tối thiểu để Hoàn thành & Đóng Task 08

**Nguyên tắc:** Tuyệt đối **không** tái huấn luyện mô hình Test, **không** thay đổi dữ liệu V2 hay predictions/metrics của Task 06 (`results/model_evaluation/*`). Chỉ bổ sung phần diễn giải hậu kiểm trên mô hình cố định tiền Validation / tiền Test (`get_purged_train_mask`):

1. **Bổ sung Permutation Importance thống nhất cho `XGBoost` và `Ridge` trên Validation 2024 (bắt buộc để chuyển Mục 3 từ `PARTIAL` sang `COMPLETED`):**
   - Viết helper dùng chung trong `src/evaluation/error_analysis.py` (tương tự `extract_rf_feature_importance`, dùng mô hình cố định fit trước `2024-01-03` đánh giá permutation `n_repeats=15` trên `2024-01-03..2024-12-18`, tuyệt đối không chạm Test 2025).
   - Xuất cột `val_perm_importance_mae` và `val_perm_importance_std` vào `ridge_coefficients_by_horizon.csv` và `xgboost_feature_importance.csv` (hoặc một bảng tổng hợp mới `results/model_analysis/permutation_importance_comparison.csv`) kèm 1 biểu đồ so sánh Top features theo `MAE Increase (Triệu VND)` giữa `XGBoost`, `Ridge`, `RF`.
   - Giữ nguyên tuyên bố phạm vi **Phương án A** (mô hình cố định tiền 2024, giải thích hiện tượng bão hòa `time_idx`).

2. **Bổ sung chẩn đoán phần dư nhẹ & kiểm tra Holm-Bonferroni (khuyến nghị, chi phí thấp):**
   - Thêm 1 kiểm tra residual nhanh (scatter `Predicted vs Residual` + `Residual ACF` ở `h=1` cho `XGBoost` & `Ridge` trên tập Test đã lưu, 1 biểu đồ PNG).
   - Bổ sung cột `unit_wilcoxon_p_holm` vào `baseline_improvement.csv` và ghi chú ngắn vào `model_generalization_analysis.md`.
   - *(Tùy chọn, không bắt buộc nếu giữ nhẹ thư viện)*: Thêm PDP 1D/2D bằng `sklearn.inspection.PartialDependenceDisplay` (đã có sẵn trong `scikit-learn`, không cần cài thêm `shap`) cho top 3–4 đặc trưng của `XGBoost` trên tập pre-Test slice.

3. **Chuẩn hóa hồ sơ đóng Task 08 (không cần nhân bản notebook nếu không yêu cầu):**
   - Hai lựa chọn cho cấu trúc notebook/báo cáo:
     - **Phương án gọn (khuyến nghị):** Giữ nguyên `notebooks/07_error_analysis_model_interpretation.ipynb` để không phá vỡ lịch sử thực nghiệm đã audit, bổ sung các cell mới cho Permutation Importance của `XGBoost`/`Ridge` + Residual Diagnostics, chạy lại `NB07`, cập nhật [model_interpretation_report.md](file:///D:/Filehoc/beehexa/olist-revenue-forecasting/reports/model_analysis/model_interpretation_report.md), và tạo `reports/model_analysis/task_08_completion_report.md` (hoặc ghi bảng ánh xạ `Task 01–08` rõ ràng trong `README.md` và `NB01`).
     - **Phương án tách notebook:** Chỉ tách riêng `notebooks/08_model_interpretation_analysis.ipynb` nếu giảng viên/quy trình yêu cầu bắt buộc mỗi số Task tương ứng đúng một file `.ipynb`.

4. **Chạy lại kiểm thử hồi quy:**
   - Cập nhật `tests/test_model_analysis.py` kiểm tra permutation importance cho cả 3 họ mô hình + `unit_wilcoxon_p_holm`, đảm bảo `100%` `unittest` đạt (`37+` tests PASS) và không làm thay đổi bất kỳ giá trị nào trong `results/model_evaluation/*`.

---

## 4. Danh sách Artifacts Cần Có Khi Đóng Task 08

Để nghiệm thu trọn vẹn **Task 08 — Model Interpretation & Analysis**, project cần có đủ bộ artifacts sau (phần lớn đã có sẵn, chỉ cần bổ sung mục đánh dấu `[MỚI / CẬP NHẬT]`):

1. **Mã nguồn & Kiểm thử:**
   - `src/evaluation/error_analysis.py` *(cập nhật: thêm Permutation Importance chung cho 3 mô hình + `unit_wilcoxon_p_holm`)*
   - `tests/test_model_analysis.py` *(cập nhật kiểm thử các trường mới; toàn bộ suite PASS)*
2. **Notebook đã chạy end-to-end (Exit `0`, kernel `olist-forecast`):**
   - `notebooks/07_error_analysis_model_interpretation.ipynb` *(hoặc tách `08_model_interpretation_analysis.ipynb` nếu chọn phương án tách)*
3. **Bảng kết quả (`results/model_analysis/`):**
   - Toàn bộ 10 file CSV hiện có (`test_error_metrics_by_model.csv`, `test_error_by_window.csv`, `test_error_by_weekday.csv`, `test_error_by_promo_status.csv`, `test_error_by_horizon.csv`, `ridge_coefficients_by_horizon.csv`, `random_forest_feature_importance.csv`, `xgboost_feature_importance.csv`, `baseline_improvement.csv`, `window_stability_summary.csv`)
   - `[MỚI]` `permutation_importance_comparison.csv` *(so sánh permutation MAE drop của `XGBoost`, `Ridge`, `RF` trên cùng tập Validation 2024)*
4. **Biểu đồ trực quan (`reports/model_analysis/`, 150 DPI):**
   - Toàn bộ 12 biểu đồ hiện có (`01`..`12`, gồm `05_actual_vs_predicted_2025_detail.png`)
   - `[MỚI]` Biểu đồ `13_permutation_importance_all_models.png` *(so sánh Permutation Importance 3 họ ML)* và `14_residual_diagnostics_test.png` *(Residual vs Predicted & Residual ACF tại `h=1`)*
5. **Báo cáo & Nghiệm thu (`reports/model_analysis/` & `reports/`):**
   - `error_analysis_report.md`
   - `model_interpretation_report.md` *(cập nhật phần đối chiếu Permutation Importance của XGBoost & Ridge)*
   - `model_generalization_analysis.md` *(cập nhật ghi chú Holm-Bonferroni nếu bổ sung)*
   - `final_research_conclusion.md`
   - `[MỚI]` `task_08_completion_report.md` *(xác nhận đóng Task 08 và ánh xạ rõ Task 06–07–08)*
   - `reports/final_independent_audit.md` *(cập nhật xác nhận sau khi bổ sung các artifact Task 08)*
