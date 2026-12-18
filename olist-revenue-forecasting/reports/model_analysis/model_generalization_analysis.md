# Báo cáo Phân tích Khả năng Tổng quát hóa (Validation 2024 vs Test 2025) — Task 07

**Đề tài:** Nghiên cứu và ứng dụng các mô hình học máy trong dự báo doanh thu thương mại điện tử  
**Dữ liệu:** NovaCommerce V2 (`2021-01-01` đến `2025-12-31`, `1,826` ngày)  
**Nguồn số liệu:** `results/model_analysis/{window_stability_summary,baseline_improvement}.csv` và `reports/model_analysis/{11_baseline_improvement,12_validation_vs_test_performance,14_residual_diagnostics_test}.png`.

---

## 1. Bảng So sánh Validation (2024, 364d) vs Test (2025, 364d)

| Mô hình | Val Rank | Test Rank | Val MAE (M VND) | Test MAE (M VND) | MAE Gap (%) | Test Window CV (%) |
|---|---:|---:|---:|---:|---:|---:|
| **XGBoost Regressor** | **1** | **1** | **57.13M** | **68.33M** | **+19.60%** | 35.60% |
| **Ridge Regression** | 3 | 2 | 59.48M | 71.65M | +20.47% | 36.29% |
| **Random Forest Regressor** | 2 | 3 | 57.82M | 72.39M | +25.21% | **34.13%** |
| Seasonal Naive Forecast | 4 | 4 | 75.37M | 96.34M | +27.83% | 39.90% |
| Naive Forecast | 5 | 5 | 81.22M | 100.56M | +23.81% | 36.03% |

**Nhận xét chính:**
1. **`XGBoost Regressor`** đạt `MAE` điểm thấp nhất trên cả Validation (`57.13M`) và Test (`68.33M`), với khoảng cách tổng quát hóa nhỏ nhất (`+19.60%`).
2. **`Ridge Regression`** giữ mức tăng sai số thấp (`+20.47%`) và nhỉnh hơn `Random Forest` (`+25.21%`) trên Test nhờ thích nghi ổn định hơn với các tuần doanh thu cao của năm 2025 (`77/364` ngày vượt Q95 tập train).

---

## 2. Phân tích Thống kê, Giả định & Ranh giới Kết luận (`n = 26` Windows, `364` ngày)

### 2.1. Phân biệt hai phương pháp Bootstrap và kiểm định cấp ngày vs cấp khối
1. **Kiểm định ghép cặp cấp ngày (`wilcoxon_p_unadjusted`, `paired_t_p_unadjusted` với $n = 364$):** Vì mỗi cửa sổ dự báo gồm 14 ngày liên tiếp từ cùng một `forecast_origin`, sai số ngày vi phạm giả định độc lập i.i.d.; do đó p-value cấp ngày chỉ mang tính tham khảo mô tả và dễ thổi phồng mức ý nghĩa.
2. **Kiểm định Wilcoxon ở mức khối (`unit_wilcoxon_p` với $n = 26$ windows không chồng lấn):** So sánh `MAE` trung bình từng cửa sổ 14 ngày. Kiểm tra tự tương quan bậc 1 của chuỗi sai khác window cho giá trị nhỏ (`-0.177` đến `+0.109`), cho thấy 26 cửa sổ gần với các khối đánh giá độc lập.
3. **So sánh hai biến thể Bootstrap 95% CI:**
   - **Moving-Block Bootstrap (`block_boot_95ci`, `block_len = 14`):** Lấy mẫu lại các đoạn trượt 14 ngày liên tiếp trên vector 364 sai số (các đoạn trượt có thể cắt ngang ranh giới 2 cửa sổ kề nhau).
   - **Window-Cluster Bootstrap (`cluster_boot_95ci`, `n_boot = 5000`):** Lấy mẫu lại nguyên vẹn $n = 26$ cửa sổ 14 ngày không chồng lấn, bảo toàn đúng cấu trúc thiết kế từng forecast origin.

### 2.2. Bảng Tổng hợp So sánh trên Tập Test 2025 (`results/model_analysis/baseline_improvement.csv`)

Hiệu chỉnh đa kiểm định **Holm-Bonferroni (`unit_wilcoxon_p_holm`)** chỉ được áp dụng riêng rẽ trên kiểm định cấp khối `unit_wilcoxon_p` ($n = 26$ windows không chồng lấn) bên trong từng họ giả thuyết đồng nhất (`Validation_vs_Baselines` $m=6$, `Test_vs_Baselines` $m=6$, `Test_Pairwise_ML` $m=3$), **không** trộn p-value ngày (`n=364`) và **không** gộp chéo giữa Validation và Test:

| So sánh (Model vs Reference) | MAE Diff (M VND) | Cải thiện (%) | Thắng Window | Moving-Block 95% CI | Window-Cluster 95% CI | Window Wilcoxon $p$ ($n=26$) | Holm Adjusted $p_{\text{holm}}$ |
|---|---:|---:|---:|---|---|---:|---:|
| **XGBoost vs Naive** | -32.23M | **+32.05%** | **23 / 26** | `[-41.67M, -22.40M]` | `[-43.21M, -21.49M]` | **`3.28e-06`** | **`1.31e-05`** |
| **Ridge vs Naive** | -28.91M | +28.75% | 21 / 26 | `[-39.26M, -19.41M]` | `[-40.22M, -17.73M]` | `7.02e-05` | `7.02e-05` |
| **RF vs Naive** | -28.16M | +28.01% | 22 / 26 | `[-37.98M, -19.01M]` | `[-38.99M, -17.69M]` | `9.15e-06` | `1.85e-05` |
| **XGBoost vs Seasonal Naive** | -28.01M | **+29.07%** | **25 / 26** | `[-36.55M, -18.41M]` | `[-39.85M, -18.45M]` | **`1.49e-07`** | **`8.94e-07`** |
| **Ridge vs Seasonal Naive** | -24.69M | +25.63% | 22 / 26 | `[-33.49M, -16.17M]` | `[-35.74M, -15.30M]` | `6.17e-06` | `1.85e-05` |
| **RF vs Seasonal Naive** | -23.94M | +24.85% | 23 / 26 | `[-32.59M, -15.16M]` | `[-35.79M, -14.55M]` | `2.09e-06` | `1.04e-05` |
| **XGBoost vs RF (Pairwise)** | -4.06M | **+5.61%** | **20 / 26** | `[-6.25M, -1.37M]` | `[-6.69M, -1.48M]` | **`0.0061`** | **`0.0184`** |
| **Ridge vs XGBoost (Pairwise)** | +3.32M | -4.86% | 8 / 26 | `[-0.27M, +5.69M]` | `[+0.31M, +6.46M]` | **`0.0594`** | **`0.1187`** |
| **Ridge vs RF (Pairwise)** | -0.74M | +1.03% | 10 / 26 | `[-4.04M, +1.43M]` | `[-4.03M, +2.11M]` | `0.6171` | `0.6171` |

*(Ghi chú: Toàn bộ 6 so sánh `Validation_vs_Baselines` trên 26 Validation folds cũng giữ $p_{\text{holm}} \le 7.02\times 10^{-5}$. Chi tiết cột `wilcoxon_p_unadjusted` ($n=364$) và `holm_family` xem tại `baseline_improvement.csv`.)*

### 2.3. Diễn giải Trung thực Cặp `XGBoost vs Ridge`
- **Các tín hiệu không đồng nhất sát ngưỡng $\alpha = 0.05$:**
  - `XGBoost` có MAE điểm thấp hơn `Ridge` `-3.32M VND` (`68.33M` vs `71.65M`), thắng `18/26` windows và `Wilcoxon n=364` cho $p = 0.0242$, nhưng `Wilcoxon n=364` giả định độc lập từng ngày nên chưa đủ tin cậy.
  - Ở cấp khối đúng thiết kế: **`Window Wilcoxon (n=26)` cho $p = 0.0594$ ($> 0.05$)**, sau hiệu chỉnh **Holm-Bonferroni ($m=3$) tăng lên $p_{\text{holm}} = 0.1187$**, và **`Moving-Block 95% CI` cho `[-0.27M, +5.69M]` (chứa `0`)**; trong khi **`Window-Cluster 95% CI` cho `[+0.31M, +6.46M]`** (tương ứng `XGBoost - Ridge` nằm trong `[-6.46M, -0.31M]`, chỉ vừa thoát `0` ở đầu trên `-0.31M`).
  - **Sự khác biệt giả định:** `Wilcoxon` kiểm tra vị trí trung vị thứ hạng sai khác theo từng cửa sổ (phi tham số, ít nhạy với một vài cửa sổ chênh lệch lớn), còn `Cluster Bootstrap` lấy mẫu trung bình cộng (nhạy hơn với các cửa sổ Q4 khi `XGBoost` hơn `Ridge` rõ nét), và `Moving-Block` thêm nhiễu do cắt ngang biên cửa sổ.
- **Kết luận thống kê chính thức:**
  1. Cả 3 mô hình ML đều vượt trội có ý nghĩa thống kê rất mạnh so với `Naive` và `Seasonal Naive` trên mọi phương pháp ($p_{\text{holm}} \le 7.02\times 10^{-5}$ ở cấp khối).
  2. `XGBoost Regressor` vượt trội có ý nghĩa thống kê so với `Random Forest Regressor` ($p = 0.0061$, $p_{\text{holm}} = 0.0184$, thắng `20/26` windows, cả hai CI hoàn toàn âm).
  3. **Đối với `XGBoost` vs `Ridge`, sau kiểm tra cả `Window Wilcoxon` ($p = 0.0594$, $p_{\text{holm}} = 0.1187$) lẫn `Moving-Block CI`, bằng chứng thống kê hiện tại không đủ để tuyên bố `XGBoost` vượt trội thống kê so với `Ridge` ở mức $\alpha = 0.05$** — chỉ nên kết luận `XGBoost` đạt hiệu năng điểm tốt nhất và xu hướng thực nghiệm thuận lợi hơn trên `18/26` cửa sổ.

---

## 3. Chẩn đoán Phần dư (Residual Diagnostics) trên Test 2025 — `XGBoost` vs `Ridge`

Nguồn: [14_residual_diagnostics_test.png](file:///D:/Filehoc/beehexa/olist-revenue-forecasting/reports/model_analysis/14_residual_diagnostics_test.png) (sử dụng nguyên prediction đã lưu, không dùng lại để chỉnh sửa hay chọn mô hình):
- **Residual vs Predicted & Residual Distribution (`n = 364`, `signed_error = predicted - actual`):**
  - `XGBoost Regressor`: `ME = -17.99M`, `Median = -6.50M`, `Std = 91.40M`, lệch trái (`Skew = -0.9280`, biên `[-563.96M, +237.54M]`).
  - `Ridge Regression`: `ME = -20.46M`, `Median = -13.01M`, `Std = 96.08M`, lệch trái tương tự (`Skew = -0.9861`, biên `[-585.86M, +253.04M]`).
  - Phần lớn đuôi lệch âm xuất phát từ `31` ngày Promo chưa quan sát trước, trong khi `333` ngày Non-Promo phân bố tương đối tập trung quanh `0`.
- **Residual ACF có kiểm soát cấu trúc (`h = 1` cố định theo `26` forecast origins không chồng lấn):**
  - Không nối ghép 364 điểm hỗn hợp `h=1..14` qua ranh giới các rolling windows để tránh trộn chân trời và hiệu ứng nhảy gốc. Chọn duy nhất chân trời `h = 1` tại mỗi forecast origin (`26` gốc cách đều `14` ngày từ `2025-01-01` đến `2025-12-17`).
  - **Kết quả:** `0/8` lag (`14d..112d`) vượt ngưỡng Bartlett 95% (`±0.384`) ở cả `XGBoost` (lag 1 = `-0.1076`, max `|ACF| = 0.3223` tại lag 7 / `98d`) và `Ridge` (lag 1 = `-0.2036`, max `|ACF| = 0.2665` tại lag 7 / `98d`).
  - **Giới hạn diễn giải:** Cỡ mẫu `n = 26` nhỏ nên khoảng tin cậy rộng (`±0.384`), mỗi bước lag ứng với `14` ngày lịch (không kiểm định tự tương quan ngày-kế-ngày), và ACF vẫn chịu ảnh hưởng từ các cú sốc khuyến mãi lớn.
