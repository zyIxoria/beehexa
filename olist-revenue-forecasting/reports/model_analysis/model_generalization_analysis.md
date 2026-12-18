# Báo cáo Phân tích Khả năng Tổng quát hóa (Validation 2024 vs Test 2025) — Task 07

**Đề tài:** Nghiên cứu và ứng dụng các mô hình học máy trong dự báo doanh thu thương mại điện tử  
**Dữ liệu:** NovaCommerce V2 (`2021-01-01` đến `2025-12-31`, `1,826` ngày)  
**Nguồn số liệu:** `results/model_analysis/{window_stability_summary,baseline_improvement}.csv` và `reports/model_analysis/{11_baseline_improvement,12_validation_vs_test_performance}.png`.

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

| So sánh (Model vs Reference) | MAE Diff (M VND) | Cải thiện (%) | Thắng Window | Moving-Block 95% CI | Window-Cluster 95% CI | Wilcoxon $p$ ($n=364$, unadj.) | Window Wilcoxon $p$ ($n=26$) |
|---|---:|---:|---:|---|---|---:|---:|
| **XGBoost vs Naive** | -32.23M | **+32.05%** | **23 / 26** | `[-41.67M, -22.40M]` | `[-43.21M, -21.49M]` | `3.30e-16` | **`3.28e-06`** |
| **Ridge vs Naive** | -28.91M | +28.75% | 21 / 26 | `[-39.26M, -19.41M]` | `[-40.22M, -17.73M]` | `6.17e-15` | `7.02e-05` |
| **RF vs Naive** | -28.16M | +28.01% | 22 / 26 | `[-37.98M, -19.01M]` | `[-38.99M, -17.69M]` | `4.02e-14` | `9.15e-06` |
| **XGBoost vs Seasonal Naive** | -28.01M | **+29.07%** | **25 / 26** | `[-36.55M, -18.41M]` | `[-39.85M, -18.45M]` | `7.04e-10` | **`1.49e-07`** |
| **Ridge vs Seasonal Naive** | -24.69M | +25.63% | 22 / 26 | `[-33.49M, -16.17M]` | `[-35.74M, -15.30M]` | `6.57e-08` | `6.17e-06` |
| **RF vs Seasonal Naive** | -23.94M | +24.85% | 23 / 26 | `[-32.59M, -15.16M]` | `[-35.79M, -14.55M]` | `1.44e-07` | `2.09e-06` |
| **XGBoost vs RF (Pairwise)** | -4.06M | **+5.61%** | **20 / 26** | `[-6.25M, -1.37M]` | `[-6.69M, -1.48M]` | `3.57e-04` | **`0.0061`** |
| **Ridge vs XGBoost (Pairwise)** | +3.32M | -4.86% | 8 / 26 | `[-0.27M, +5.69M]` | `[+0.31M, +6.46M]` | `0.0242` | **`0.0594`** |
| **Ridge vs RF (Pairwise)** | -0.74M | +1.03% | 10 / 26 | `[-4.04M, +1.43M]` | `[-4.03M, +2.11M]` | `0.2924` | `0.6171` |

### 2.3. Diễn giải Trung thực Cặp `XGBoost vs Ridge`
- **Các tín hiệu không đồng nhất sát ngưỡng $\alpha = 0.05$:**
  - `XGBoost` có MAE điểm thấp hơn `Ridge` `-3.32M VND` (`68.33M` vs `71.65M`), thắng `18/26` windows và `Wilcoxon n=364` cho $p = 0.0242$, nhưng `Wilcoxon n=364` giả định độc lập từng ngày nên chưa đủ tin cậy.
  - Ở cấp khối đúng thiết kế: **`Window Wilcoxon (n=26)` cho $p = 0.0594$ ($> 0.05$)** và **`Moving-Block 95% CI` cho `[-0.27M, +5.69M]` (chứa `0`)**; trong khi **`Window-Cluster 95% CI` cho `[+0.31M, +6.46M]`** (tương ứng `XGBoost - Ridge` nằm trong `[-6.46M, -0.31M]`, chỉ vừa thoát `0` ở đầu trên `-0.31M`).
  - **Sự khác biệt giả định:** `Wilcoxon` kiểm tra vị trí trung vị thứ hạng sai khác theo từng cửa sổ (phi tham số, ít nhạy với một vài cửa sổ chênh lệch lớn), còn `Cluster Bootstrap` lấy mẫu trung bình cộng (nhạy hơn với các cửa sổ Q4 khi `XGBoost` hơn `Ridge` rõ nét), và `Moving-Block` thêm nhiễu do cắt ngang biên cửa sổ.
- **Kết luận thống kê chính thức:**
  1. Cả 3 mô hình ML đều vượt trội có ý nghĩa thống kê rất mạnh so với `Naive` và `Seasonal Naive` trên mọi phương pháp ($p \le 7.02\times 10^{-5}$ ở cấp khối).
  2. `XGBoost Regressor` vượt trội có ý nghĩa thống kê so với `Random Forest Regressor` ($p = 0.0061$, thắng `20/26` windows, cả hai CI hoàn toàn âm).
  3. **Đối với `XGBoost` vs `Ridge`, bằng chứng thống kê hiện tại chưa đủ chắc chắn để tuyên bố `XGBoost` vượt trội thống kê tuyệt đối so với `Ridge` ở mức $\alpha = 0.05$** — chỉ nên kết luận `XGBoost` đạt hiệu năng điểm tốt nhất và xu hướng thực nghiệm thuận lợi hơn trên `18/26` cửa sổ.
