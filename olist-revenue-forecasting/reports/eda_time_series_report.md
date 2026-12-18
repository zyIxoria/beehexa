# Báo cáo Exploratory Data Analysis & Time Series Diagnostics (Task 04 — Synthetic-Only)

> **Đề tài:** *Nghiên cứu và ứng dụng các mô hình học máy trong dự báo doanh thu thương mại điện tử.*  
> **Dữ liệu đầu vào:** `data/synthetic/processed/daily_delivered_revenue.csv` (mô phỏng **NovaCommerce**, `Synthetic`, `random_seed = 42`, `2023-01-01` → `2024-12-31`, đơn vị `VND`).  
> **Notebook thực thi:** [notebooks/04_eda_time_series_diagnostics.ipynb](file:///D:/Filehoc/beehexa/olist-revenue-forecasting/notebooks/04_eda_time_series_diagnostics.ipynb)

---

## 1. Giới thiệu

Task 04 thực hiện phân tích khám phá (EDA) và chẩn đoán đặc trưng chuỗi thời gian nhằm trả lời câu hỏi nghiên cứu: **Chuỗi `daily_delivered_revenue` có những đặc tính thống kê và thời gian nào, và các đặc tính đó đặt ra yêu cầu gì cho bài toán dự báo `14` ngày tiếp theo?** Toàn bộ số liệu dưới đây được tính toán trực tiếp từ dữ liệu thực tế; không loại bỏ ngoại lai, không tạo supervised features và không huấn luyện mô hình trong Task này.

---

## 2. Dataset Overview

- **Số quan sát:** `731` ngày liên tục (`2023-01-01` → `2024-12-31`), `0` ngày thiếu, `0` ngày trùng, `0` giá trị null hoặc âm, kiểu `int64`.
- **Tổng doanh thu 24 tháng:** **`174,551,663,000` VND** (~`174.55` tỷ VND).
- **Biến mục tiêu:** Doanh thu hàng hóa mô phỏng gán hồi cứu theo `order_date` cho các đơn thỏa mãn đồng thời `order_status == "delivered"` và `payment_status == "paid"` (không gồm phí vận chuyển).

---

## 3. Revenue Distribution

| Chỉ tiêu phân phối | Giá trị đo được |
| :--- | ---: |
| Mean (`VND/ngày`) | `238,784,764.71` |
| Median (`VND/ngày`) | `226,382,000.00` |
| Standard Deviation (`VND`) | `89,253,054.43` |
| Coefficient of Variation (`CV`) | `37.38%` |
| Min / Max (`VND`) | `61,890,000` / `799,204,000` |
| Q1 (25%) / Q3 (75%) / IQR (`VND`) | `178,811,000` / `284,033,000` / `105,222,000` |
| P95 / P99 (`VND`) | `390,985,500` / `536,836,900` |
| Skewness / Excess Kurtosis | `1.3669` / `4.1689` |
| Jarque-Bera test (`stat` / `p-value`) | `746.79` / `6.857e-163` |

![Target Distribution](eda/01_target_distribution.png)

*Nhận xét:* Phân phối lệch phải rõ rệt (`Mean > Median`, `Skewness = 1.3669`, `Excess Kurtosis = 4.1689`) và không tuân theo phân phối chuẩn (`Jarque-Bera p = 6.857e-163`), chủ yếu do sự hiện diện của các ngày cao điểm cuối năm và ngày khuyến mãi. Vì các thuật toán cây (Random Forest, XGBoost) không giả định phân phối chuẩn và việc giữ nguyên đơn vị VND giúp trực tiếp tính `MAE`/`RMSE` bằng VND, không mặc định log-transform target ở giai đoạn này.

---

## 4. Trend Analysis

- **Hồi quy xu hướng tuyến tính (OLS chẩn đoán):** Slope toàn kỳ `+213,220.23 VND/ngày` (`R² = 0.2545`, `p = 1.891e-48`, Pearson `r(time, revenue) = 0.5045`). Tương quan giữa số đơn hàng ngày và doanh thu là `r = 0.9562`.
- **Đối chiếu theo nửa năm (`Mean` VND/ngày / `Mean Orders`):**
  - `2023-H1`: `182.60M` VND (`149.45` đơn/ngày)
  - `2023-H2`: `230.43M` VND (`190.15` đơn/ngày)
  - `2024-H1`: `242.16M` VND (`196.13` đơn/ngày)
  - `2024-H2`: `299.07M` VND (`247.31` đơn/ngày)
- **Tăng trưởng cùng kỳ theo Quý (YoY Mean Daily Revenue `2024` vs. `2023`):**
  - `Q1`: `163.11M` → `225.23M` (**`+38.09%`**)
  - `Q2`: `201.88M` → `259.09M` (**`+28.34%`**)
  - `Q3`: `199.48M` → `278.10M` (**`+39.41%`**)
  - `Q4`: `261.38M` → `320.04M` (**`+22.45%`**)

![Trend Analysis](eda/02_trend_analysis.png)
![Monthly and Quarterly Trend](eda/03_monthly_quarterly_trend.png)

*Nhận xét:* Doanh thu tăng trưởng liên tục từ 2023 sang 2024 qua tất cả 4 quý cùng kỳ (chứng tỏ đây là xu hướng thực sự chứ không chỉ do cao điểm vài tháng Q4). Tốc độ tăng YoY ở `Q4` (`+22.45%`) chậm hơn `Q1` (`+38.09%`) và `Q3` (`+39.41%`), phù hợp với đặc tính tăng trưởng dần bão hòa theo thiết kế.

---

## 5. Seasonality Analysis

### 5.1. Weekly Seasonality (`Mon–Sun` & OLS + HAC `maxlags=7` + Holm-Bonferroni)
| Thứ | Số ngày | Mean (triệu VND) | Median (triệu VND) | Std (triệu VND) | CV (%) | Coef vs. Mon (HAC, VND) | `p-value (Holm)` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Mon` | 105 | 258.92 | 241.01 | 90.15 | 34.82% | *Nhóm tham chiếu* | — |
| `Tue` | 105 | 252.78 | 243.79 | 84.75 | 33.53% | `-6,353,425` | `1.0000` (NS) |
| `Wed` | 104 | 251.86 | 241.96 | 82.23 | 32.65% | `-6,732,021` | `1.0000` (NS) |
| `Thu` | 104 | 257.61 | 235.13 | 105.49 | 40.95% | `-1,202,102` | `1.0000` (NS) |
| `Fri` | 104 | 279.99 | 271.33 | 85.64 | 30.59% | `+20,972,462` | `0.1781` (NS; raw `0.0445`) |
| `Sat` | 104 | 187.47 | 180.58 | 59.98 | 31.99% | `-71,764,734` | **`0.0000`** (`p < 0.001`) |
| `Sun` | 105 | 183.08 | 176.04 | 58.86 | 32.15% | `-75,625,851` | **`0.0000`** (`p < 0.001`) |

- **Joint Wald test** cho 6 biến giả thứ trong tuần dưới sai số chuẩn `HAC (maxlags=7)` kiểm soát `time_idx`: **`F = 260.3117`, `p = 2.562e-53`**. Cuối tuần (`Sat`, `Sun`) thấp hơn có ý nghĩa thống kê rất mạnh so với đầu/giữa tuần.

### 5.2. Monthly, Quarterly, Annual & Promotion Patterns
- **Theo tháng (`2023` vs `2024`):** Tháng 1–2 ở mức nền thấp (`190.06M` và `190.59M` VND/ngày gộp 2 năm), tăng dần giữa năm (`219.40M–240.63M`), và đạt đỉnh vào Tháng 11–12 (`301.37M` và `308.65M` VND/ngày — gấp **`1.60x`** giai đoạn Tháng 1–2). Tuy nhiên, chuỗi chỉ có **`2` chu kỳ năm (`2023`, `2024`)**, do đó **không khẳng định chắc chắn** đã chứng minh quy luật annual seasonality dài hạn.
- **Khuyến mãi (`is_promo_period` — chỉ phục vụ mô tả):** `44` ngày khuyến mãi có Mean `356.67M` VND (Median `322.48M`), so với `687` ngày thường có Mean `231.23M` VND (Median `222.16M`) — chênh **`+54.25%` Mean** (`+45.15%` Median). Không suy diễn quan hệ nhân quả và không tự động đưa `is_promo_period` làm predictor tương lai nếu chưa biết trước tại forecast origin.

![Seasonality Patterns](eda/04_seasonality_patterns.png)

---

## 6. Time Series Decomposition (`period = 7`)

| Mô hình phân rã | Resid Std (2023) | Resid Std (2024) | Tỷ lệ Std 2024/2023 | Nhận xét chính |
| :--- | ---: | ---: | :---: | :--- |
| **Additive (`period=7`)** | `48,167,488` VND | `63,412,892` VND | `1.32x` | Phương sai phần dư chiếm `39.76%` tổng phương sai và phình to theo mức nền |
| **Multiplicative (`period=7`)** | `0.2170` | `0.2144` | **`0.99x`** | Độ lệch chuẩn tương đối gần như không đổi qua 2 năm (overall `0.2156`) |

- **Hệ số mùa vụ tuần dạng nhân:** `Mon=1.081`, `Tue=1.050`, `Wed=1.058`, `Thu=1.067`, `Fri=1.186`, `Sat=0.790`, `Sun=0.768`. Thành phần chu kỳ tuần ổn định rõ rệt qua 2023 và 2024, nhưng cấu trúc dao động tỷ lệ thuận với mức nền (multiplicative). Không dùng `period=365` làm bằng chứng chứng minh annual seasonality do độ dài chuỗi chỉ có `731` ngày.

![Time Series Decomposition](eda/05_ts_decomposition_period7.png)

---

## 7. Autocorrelation & Partial Autocorrelation

Ngưỡng tham chiếu 95% (`±1.96/√N`): **`±0.0725`** (`N = 731` chuỗi gốc; `N = 730` sai phân bậc 1). PACF tính bằng `method='ywm'`.

| Lag | ACF (Gốc) | ACF (Sai phân 1) | PACF `ywm` (Gốc) | PACF `ywm` (Sai phân 1) |
| ---: | ---: | ---: | ---: | ---: |
| `1` | `0.4182` | `-0.3955` | `0.4182` | `-0.3955` |
| `2` | `0.2952` | `-0.1028` | `0.1458` | `-0.3073` |
| `3` | `0.2941` | `0.0431` | `0.1582` | `-0.1722` |
| `7` | `0.4221` | `0.1731` | `0.2612` | `-0.0888` |
| `14` | `0.4439` | `0.2373` | `0.2400` | `-0.0458` |
| `21` | `0.4216` | `0.2883` | `0.1741` | `0.1087` |
| `28` | `0.3537` | `0.1603` | `0.0518` | `0.0151` |

- **Ljung-Box test:** Bác bỏ giả thuyết nhiễu trắng ở cả chuỗi gốc (`p = 2.84e-112` tại lag 7; `6.88e-201` tại lag 14) lẫn chuỗi sai phân bậc 1 (`p = 5.42e-30` tại lag 7; `6.88e-38` tại lag 14).
- *Diễn giải:* Chuỗi gốc có tự tương quan cao kéo dài phần lớn do xu hướng tăng + chu kỳ tuần. Sau khi lấy sai phân bậc 1, `ACF(1)` âm (`-0.3955` — hiện tượng over-differencing ngắn hạn điển hình khi sai phân thành phần dao động quanh trend), trong khi `ACF` tại các bội số của `7` (`0.1731`, `0.2373`, `0.2883`, `0.1603`) vẫn dương vượt ngưỡng `0.0725`, cung cấp bằng chứng hỗ trợ sự tồn tại của cấu trúc phụ thuộc chu kỳ `7` ngày. Không tự động suy ra bậc ARIMA chỉ từ đồ thị này.

![ACF and PACF Diagnostics](eda/06_acf_pacf_diagnostics.png)

---

## 8. Stationarity Analysis (`ADF` & `KPSS`)

| Chuỗi | Kiểm định | Deterministic | Statistic | `p-value` | Lags | Critical Values (`1% / 5% / 10%`) | Kết luận ở mức `5%` |
| :--- | :--- | :--- | ---: | ---: | ---: | :---: | :--- |
| `Original` | `ADF` | Constant (`c`) | `-1.5852` | `0.491019` | 20 | `-3.440 / -2.866 / -2.569` | Không bác bỏ H0 (có unit root) |
| `Original` | `KPSS` | Constant (`c`) | `3.4216` | `0.010000` | 14 | `0.739 / 0.463 / 0.347` | Bác bỏ H0 (không dừng mức hằng) |
| `Original` | `ADF` | Const + Trend (`ct`) | `-3.5661` | `0.032829` | 20 | `-3.972 / -3.417 / -3.131` | Bác bỏ H0 ở 5% (không ở 1%) |
| `Original` | `KPSS` | Const + Trend (`ct`) | `0.1613` | `0.037221` | 6 | `0.216 / 0.146 / 0.119` | Bác bỏ H0 ở 5% (không dừng tuyến tính) |
| `First Diff (d=1)` | `ADF` | Constant (`c`) | `-9.2908` | `0.000000` | 20 | `-3.440 / -2.866 / -2.569` | **Bác bỏ H0 (dừng)** |
| `First Diff (d=1)` | `KPSS` | Constant (`c`) | `0.0660` | `0.100000` | 93 | `0.739 / 0.463 / 0.347` | **Không bác bỏ H0 (dừng)** |
| `Seasonal Diff (d=7)` | `ADF` | Constant (`c`) | `-9.3745` | `0.000000` | 20 | `-3.440 / -2.866 / -2.569` | **Bác bỏ H0 (dừng)** |
| `Seasonal Diff (d=7)` | `KPSS` | Constant (`c`) | `0.0083` | `0.100000` | 7 | `0.739 / 0.463 / 0.347` | **Không bác bỏ H0 (dừng)** |

*Diễn giải sự khác biệt ADF vs. KPSS:* Trên chuỗi gốc dưới dạng `'c'`, cả ADF và KPSS đều nhất quán kết luận **không dừng**. Dưới dạng `'ct'`, ADF bác bỏ unit root ở mức 5% (`p = 0.0328`) nhưng KPSS cũng bác bỏ tính dừng quanh xu hướng tuyến tính (`p = 0.0372`) — nguyên nhân hợp lý là xu hướng tăng của chuỗi có tính phi tuyến (logistic bão hòa) kết hợp biến động mạnh cuối năm nên một đường xu hướng thẳng chưa khử hết cấu trúc phần dư. Trên `d=1` và `d=7`, cả hai kiểm định đồng thuận chuỗi dừng hoàn toàn.

---

## 9. Volatility Analysis

- **Theo năm:** `2023` (`Std = 74.20M`, `CV = 35.89%`, trung bình `|daily % change| = 33.50%`) so với `2024` (`Std = 91.58M`, `CV = 33.82%`, trung bình `|daily % change| = 31.45%`). Độ lệch chuẩn tuyệt đối tăng theo quy mô doanh thu nhưng **mức biến động tương đối (`CV`) ổn định nhẹ hơn ở năm 2024**.
- **Top tháng biến động mạnh theo `CV`:** `2024-11` (`41.02%`, `7` ngày promo), `2024-04` (`39.41%`, xuất hiện ngày spike `605.17M`), `2023-02` (`39.16%`), `2023-12` (`38.65%`, `5` ngày promo), `2023-11` (`37.23%`, `7` ngày promo).
- *Lưu ý:* Đây là chẩn đoán mô tả; không kết luận hiệu ứng ARCH/GARCH khi chưa chạy kiểm định mô hình phương sai có điều kiện.

![Volatility Analysis](eda/07_volatility_analysis.png)

---

## 10. Outlier Analysis

- **Ngưỡng `1.5 × IQR`:** `[20,978,000 ; 441,866,000]` VND → phát hiện **`17` ngày vượt ngưỡng trên** (`0` ngày dưới ngưỡng dưới); trong đó **`10` ngày trùng `|Z-score| > 3`**.
- **Phân loại theo bằng chứng giao dịch:**
  - `Data errors`: **`0`** ngày.
  - `Promotion-driven spikes`: **`10`** ngày (gồm `2023-11-23`, `2023-11-24`, `2023-12-14`, `2024-09-09`, `2024-11-11`, `2024-11-13`, `2024-11-25`, `2024-11-28` đạt đỉnh `799.20M` VND / `Z=6.28`, `2024-12-12`, `2024-12-13`).
  - `Genuine extreme observations (non-promo)`: **`7`** ngày (`2024-04-29` đạt `605.17M` / `Z=4.10`, `2024-09-18`, `2024-10-02`, `2024-11-08`, `2024-12-03`, `2024-12-06`, `2024-12-25`), phù hợp kịch bản đột biến đơn sỉ/cao điểm trong thiết kế mô phỏng.
- Toàn bộ `17` ngày đều được **giữ nguyên** (không xóa, không winsorize).

![Outlier Analysis](eda/08_outlier_analysis.png)

---

## 11. Forecasting Implications

| Quan sát | Bằng chứng thực nghiệm | Hàm ý đối với bài toán dự báo `14` ngày |
| :--- | :--- | :--- |
| **Trend** | OLS slope `+213.2k VND/ngày` (`r=0.5045`), tăng YoY `Q1–Q4` từ `+22.45%` đến `+39.41%` | Mô hình phải nắm bắt được dịch chuyển mức nền; cần đặc biệt kiểm tra rủi ro không ngoại suy của mô hình cây (RF, XGBoost) so với Ridge khi giai đoạn Test (`2024-10-23` → `2024-12-31`) ở mức doanh thu cao nhất toàn chuỗi. |
| **Weekly seasonality** | `Sat/Sun` thấp hơn đáng kể (`HAC Wald p = 2.56e-53`), hệ số nhân ổn định `0.99x` | Cần đưa các biến lịch tuần (`day_of_week`, `is_weekend`, `sin/cos`) và lag bội số `7` (`7, 14, 21, 28`) làm giả thuyết trọng tâm cho Task 05–06. |
| **Autocorrelation** | `ACF` gốc lag `1=0.4182`, `7=0.4221`, `14=0.4439`; `Ljung-Box p < 1e-29` trên sai phân | Lịch sử ngắn hạn (`lag 1–3`) và thống kê trượt quá khứ (`shifted rolling 7/14/28`) có tiềm năng đóng góp tín hiệu dự báo cao. |
| **Non-stationarity** | Chuỗi gốc không dừng quanh hằng số (`KPSS p=0.01`, `ADF p=0.491`); `d=1` & `d=7` dừng mạnh | Không mặc định bắt buộc sai phân target cho mọi mô hình ML, nhưng cần đối chiếu thực nghiệm hiệu năng giữa các họ mô hình khi chuỗi có trend. |
| **Volatility & Spikes** | `CV = 37.38%`, biến động tuyệt đối lớn ở Q4; `17` ngày spike (trong đó `10` ngày promo) | Cần đánh giá đồng thời `MAE`, `RMSE` và `sMAPE`; lưu ý giai đoạn Test Q4 có nhiều ngày promo (`11-11`, Black Friday, `12-12`) trong khi không dùng cờ promo tương lai nếu không biết trước origin. |
| **14-day Horizon** | Cập nhật đệ quy `14` bước từ `origin` | Bắt buộc kiểm tra sai số tổng hợp lẫn đường cong sai số theo từng bước `h = 1..14` qua 5 expanding folds ở Task 06. |

---

## 12. Kết luận

Chuỗi `daily_delivered_revenue` của **NovaCommerce (`731` ngày)** mang đầy đủ các đặc tính kinh điển của dữ liệu thương mại điện tử: phân phối lệch phải, xu hướng tăng trưởng dương theo năm, chu kỳ tuần mạnh và ổn định (`Sat/Sun` thấp hơn rõ rệt), tự tương quan có ý nghĩa tại ngắn hạn và bội số của `7`, không dừng quanh mức hằng số trên chuỗi gốc nhưng dừng trên sai phân bậc `1` và `7`, cùng các đợt tăng vọt vào mùa cao điểm Q4 / ngày khuyến mãi. Do chuỗi chỉ dài `2` năm, mùa vụ năm chưa đủ chu kỳ để khẳng định dài hạn và mọi giả thuyết về feature (`lag`, `rolling`, `calendar`, `time_idx`) sẽ được kiểm chứng thực nghiệm nghiêm ngặt ở **Task 05–06**.
