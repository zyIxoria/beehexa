# Báo cáo Exploratory Data Analysis & Time Series Diagnostics (Task 04)

> **Phạm vi:** Báo cáo kết quả phân tích khám phá dữ liệu (EDA) và chẩn đoán đặc trưng chuỗi thời gian trên tập dữ liệu sạch [daily_delivered_revenue.csv](../data/processed/daily_delivered_revenue.csv) thông qua notebook [04_eda_time_series_diagnostics.ipynb](../notebooks/04_eda_time_series_diagnostics.ipynb). Mọi kết quả dưới đây được trích xuất trực tiếp từ dữ liệu thực tế; chưa thực hiện Feature Engineering, chia tập train/test hay huấn luyện mô hình.
>
> **Định nghĩa biến mục tiêu — Daily Delivered Revenue:** Tổng giá trị `order_items.price` của các đơn hàng có trạng thái `delivered`, được phân bổ hồi cứu về ngày đặt hàng (`order_purchase_timestamp`). Đây là giá trị hàng hóa của các đơn đã giao thành công; **không** phải doanh thu kế toán và **không** phải giá trị có thể quan sát đầy đủ ngay tại thời điểm đặt hàng.

---

## 1. Kiểm tra dữ liệu đầu vào (Phần A)

- **Nguồn dữ liệu:** `data/processed/daily_delivered_revenue.csv`
- **Số dòng / số cột:** **594 ngày** × **3 cột giá trị** (`daily_delivered_revenue`: `float64`, `daily_order_count`: `int64`, `daily_item_count`: `int64`) theo chỉ mục ngày `date`
- **Phạm vi thời gian:** `2017-01-05` đến `2018-08-21` (khớp `config.json`)
- **Tần suất:** Hằng ngày (`D`), **0** ngày thiếu, **0** ngày trùng lặp, **0** giá trị thiếu và **0** giá trị âm ở biến mục tiêu
- **Thống kê mô tả `daily_delivered_revenue` (`BRL`):**
  - Tổng doanh thu: **13,105,072.33 BRL**
  - Trung bình (`mean`): **22,062.41 BRL** | Độ lệch chuẩn (`std`): **12,176.84 BRL**
  - Nhỏ nhất (`min`): **396.90 BRL** | Trung vị (`median`): **20,493.47 BRL** | Lớn nhất (`max`): **149,916.58 BRL**
  - Phân vị: `p05 = 6,054.05`, `Q1 (25%) = 13,146.48`, `Q3 (75%) = 28,842.69`, `p95 = 41,112.25`, `p99 = 49,895.91` BRL

---

## 2. Phân tích xu hướng doanh thu (Phần B)

### Kết quả quan sát thực tế
- **Xu hướng tuyến tính OLS theo ngày:** Độ dốc **`+48.43 BRL/ngày`**, hệ số tương quan Pearson $r = 0.6826$ ($R^2 = 0.4660$, $p = 1.095 \times 10^{-82}$).
- **Tương quan thứ bậc Spearman theo thời gian:** $\rho = 0.7854$ ($p = 1.985 \times 10^{-125}$).
- **Mối liên hệ với số lượng đơn hàng:** Tương quan Pearson giữa `daily_delivered_revenue` và `daily_order_count` đạt **$r = 0.9664$** ($p \approx 0$), cho thấy biến động doanh thu gắn chặt với biến động số lượng đơn hàng.
- **Diễn biến theo tháng** (chi tiết trong [monthly_trend_summary.csv](eda/monthly_trend_summary.csv)):
  - **Giai đoạn mở rộng (2017-01 đến 2017-11):** Doanh thu trung bình ngày tăng liên tục từ `4,140.68 BRL` (`2017-01`, 27 ngày quan sát) lên `20,911.21 BRL` (`2017-10`) và đạt đỉnh tháng tại `2017-11` với `32,925.51 BRL/ngày` (tổng tháng `987,765.37 BRL`, `7,289` đơn `delivered`).
  - **Giai đoạn đi ngang ở mức cao (2018-01 đến 2018-08):** Doanh thu trung bình ngày dao động quanh vùng `27,998.50`–`36,315.33 BRL/ngày` (`2018-01`: `29,827.26`, `2018-04`: `32,451.14`, `2018-07`: `27,998.50`, `2018-08` trong 21 ngày đầu đạt `36,315.33 BRL/ngày`). Lưu ý các tháng biên không đủ tháng (`2017-01`: 27 ngày, `2018-08`: 21 ngày) khiến tốc độ `MoM` theo tổng tháng bị thấp giả tạo nếu không xét kèm trung bình ngày.

![Xu hướng chuỗi doanh thu và đường trung bình trượt 7 ngày, 30 ngày](eda/01_trend_daily_rolling.png)

![Doanh thu và số lượng đơn hàng theo tháng](eda/02_monthly_revenue_orders.png)

### Nhận định
Chuỗi doanh thu có **xu hướng tăng trưởng dài hạn rất rõ rệt** trong năm 2017 và chuyển sang **vùng nền cao ổn định hơn** trong nửa đầu đến tháng 08/2018; động lực chính đến từ tăng trưởng số đơn hàng chứ không phải tăng đột biến đơn giá sản phẩm.

---

## 3. Phân tích mùa vụ và lịch (Phần C)

### 3.1. Theo ngày trong tuần

**Thống kê mô tả theo thứ trong tuần:**

| Ngày trong tuần | Số quan sát | Mean (BRL) | Median (BRL) | Std (BRL) |
| :--- | ---: | ---: | ---: | ---: |
| Thứ 2 (`Mon`) | 85 | 25,411.27 | 23,257.84 | 12,823.37 |
| Thứ 3 (`Tue`) | 85 | 24,823.47 | 24,912.05 | 11,103.46 |
| Thứ 4 (`Wed`) | 84 | 24,090.13 | 21,392.72 | 11,640.97 |
| Thứ 5 (`Thu`) | 85 | 22,771.11 | 21,074.93 | 10,777.55 |
| Thứ 6 (`Fri`) | 85 | 22,293.75 | 18,916.38 | 16,812.32 |
| Thứ 7 (`Sat`) | 85 | 17,010.09 | 15,309.88 | 8,851.55 |
| Chủ Nhật (`Sun`) | 85 | 18,060.91 | 17,175.21 | 9,066.41 |

*(Lưu ý: Độ lệch chuẩn của Thứ 6 tăng cao lên `16,812.32 BRL` chủ yếu do ngày Black Friday `2017-11-24` rơi vào Thứ 6.)*

**Kiểm định thống kê (tách biệt kiểm định tổng thể và so sánh từng ngày):**
- **Kruskal-Wallis (chỉ tham khảo):** $H = 42.7349$, $p = 1.316 \times 10^{-7}$. Do chuỗi doanh thu theo ngày có tự tương quan, giả định các quan sát độc lập bị vi phạm; kết quả này có thể đánh giá quá cao mức độ ý nghĩa thống kê.
- **Hai mô hình hồi quy OLS với sai số chuẩn Newey-West / HAC** (nhóm tham chiếu: **Thứ 2**, `maxlags = 7` ứng với 1 chu kỳ tuần, đồng thời kiểm tra độ nhạy ở `maxlags = 5, 14`; chi tiết bảng đối chiếu lưu tại [weekday_hac_comparison.csv](eda/weekday_hac_comparison.csv)):
  1. *Baseline xu hướng tuyến tính:* `revenue ~ t + weekday_dummies`
  2. *Robustness xu hướng phân đoạn (mốc `2018-01-01` để kiểm tra độ nhạy chuyển pha giữa 2017 và 2018, không tuyên bố là điểm gãy cấu trúc tối ưu):* `revenue ~ t + post_2018 + post_2018_trend + weekday_dummies` (`t`: `62.76 BRL/ngày`, `p < 0.0001`; `post_2018`: `+2,004.63`, `p = 0.4885`; `post_2018_trend`: `-56.51`, `p = 0.0011`)

**A. Kiểm định Wald đồng thời cho cả 6 biến giả thứ trong tuần** ($H_0$: mọi hệ số ngày trong tuần bằng 0):

| Mô hình OLS + HAC | `maxlags = 5` (rule-of-thumb) | `maxlags = 7` (1 tuần) | `maxlags = 14` (2 tuần) |
| :--- | :---: | :---: | :---: |
| 1. Baseline xu hướng tuyến tính | $\chi^2 = 169.6116$ ($p = 5.4371 \times 10^{-34}$) | $\chi^2 = 163.5077$ ($p = 1.0700 \times 10^{-32}$) | $\chi^2 = 134.3769$ ($p = 1.5379 \times 10^{-26}$) |
| 2. Robustness xu hướng phân đoạn (`2018-01-01`) | $\chi^2 = 173.0284$ ($p = 1.0246 \times 10^{-34}$) | $\chi^2 = 165.9366$ ($p = 3.2703 \times 10^{-33}$) | $\chi^2 = 134.9663$ ($p = 1.1552 \times 10^{-26}$) |

**B. So sánh từng thứ với Thứ 2 (HAC `maxlags = 7`) kèm hiệu chỉnh Holm-Bonferroni cho 6 phép so sánh:**

| Phép so sánh (vs Thứ 2) | Tuyến tính: Hệ số (HAC SE) | Tuyến tính: `p` gốc → `p` Holm | Phân đoạn: Hệ số (HAC SE) | Phân đoạn: `p` gốc → `p` Holm | Kết luận Holm ($\alpha = 5\%$) |
| :--- | ---: | :---: | ---: | :---: | :---: |
| Thứ 3 vs Thứ 2 | `-636.19` (`712.14`) | `0.3717` → `0.3717` | `-627.96` (`705.02`) | `0.3731` → `0.3731` | Không có ý nghĩa (`False`) |
| Thứ 4 vs Thứ 2 | `-1,248.56` (`817.84`) | `0.1268` → `0.2537` | `-1,292.62` (`817.06`) | `0.1136` → `0.2273` | Không có ý nghĩa (`False`) |
| **Thứ 5 vs Thứ 2** | **`-2,446.61`** (`745.75`) | `0.0010` → **`0.0041`** | **`-2,453.31`** (`739.67`) | `0.0009` → **`0.0036`** | **Có ý nghĩa (`True`)** |
| Thứ 6 vs Thứ 2 | `-2,972.35` (`1,501.69`) | `0.0478` → **`0.1433`** | `-2,971.48` (`1,486.65`) | `0.0456` → **`0.1369`** | Không có ý nghĩa (`False`) |
| **Thứ 7 vs Thứ 2** | **`-8,304.41`** (`907.42`) | `0.0000` → **`0.0000`** | **`-8,295.97`** (`900.74`) | `0.0000` → **`0.0000`** | **Có ý nghĩa (`True`)** |
| **Chủ Nhật vs Thứ 2** | **`-7,301.97`** (`785.00`) | `0.0000` → **`0.0000`** | **`-7,285.96`** (`782.88`) | `0.0000` → **`0.0000`** | **Có ý nghĩa (`True`)** |

- **Diễn giải & Tính ổn định:** Kết quả hoàn toàn nhất quán giữa mô hình xu hướng tuyến tính và mô hình xu hướng phân đoạn (`2018-01-01`), cũng như qua các mức `maxlags = 5, 7, 14`. Kiểm định Wald đồng thời khẳng định tồn tại khác biệt tổng thể theo thứ trong tuần ($p < 10^{-26}$). Khi hiệu chỉnh đa kiểm định Holm-Bonferroni cho 6 phép so sánh riêng với Thứ 2, **Thứ 5, Thứ 7 và Chủ Nhật** giữ vững ý nghĩa thống kê ở mức 5%, trong khi **Thứ 6** (`p` gốc ~ `0.046–0.048`, bị kéo phương sai bởi Black Friday) trở nên không có ý nghĩa (`p_Holm = 0.1369–0.1433`), cùng với Thứ 3 và Thứ 4.

![Phân tích doanh thu theo ngày trong tuần](eda/03_day_of_week_analysis.png)

### 3.2. Theo giai đoạn trong tháng
- Đầu tháng (ngày 1–10, `n=196`): `mean = 22,614.83`, `median = 21,023.82 BRL`.
- Giữa tháng (ngày 11–20, `n=200`): `mean = 22,376.55`, `median = 22,170.78 BRL`.
- Cuối tháng (ngày 21–31, `n=198`): `mean = 21,198.26`, `median = 18,230.31 BRL`.
- Kiểm định Kruskal-Wallis: **$H = 5.2891$, $p = 0.0710 > 0.05$** — chênh lệch giữa các giai đoạn trong tháng **không** đạt mức ý nghĩa thống kê 5%, nên không đủ bằng chứng để khẳng định hiệu ứng ngày nhận lương.

### 3.3. Theo tháng và cửa sổ Black Friday 2017 (`2017-11-20` đến `2017-11-30`)
- Do chuỗi dài ~19,5 tháng (chỉ có đủ 1 tháng 11 duy nhất là `2017-11`), chưa đủ dữ liệu để kết luận chu kỳ mùa vụ năm ổn định.
- Trong cửa sổ 11 ngày quanh Black Friday (`2017-11-20` đến `2017-11-30`):
  - Doanh thu TB: **51,160.66 BRL/ngày** (gấp **2.38 lần** mức **21,513.39 BRL/ngày** của 583 ngày còn lại).
  - Số đơn hàng TB: **386.91 đơn/ngày** (gấp **2.47 lần** mức **156.56 đơn/ngày**).
  - Số item TB: **452.18 item/ngày** (gấp **2.53 lần** mức **178.60 item/ngày**).
  - Đỉnh cao nhất là ngày `2017-11-24` với `149,916.58 BRL`, `1,147` đơn và `1,345` item.

---

## 4. Phân tích phân phối và ngoại lai (Phần D)

- **Độ lệch (`Skewness`):** **`2.2391`** (lệch phải mạnh).
- **Độ nhọn dư (`Excess Kurtosis`):** **`19.3764`** (đuôi nặng do đỉnh khuyến mãi lớn).
- **Hệ số biến thiên (`CV`):** **`55.19%`** (mức biến động đáng kể trên toàn chuỗi).
- **Đối chiếu 6 ngày vượt ngưỡng trên IQR (`> 52,387.01 BRL`):**
  - `2017-11-24`: `149,916.58 BRL` | `1,147` đơn | `1,345` item (`111.46 BRL/item`)
  - `2017-11-25`: `59,928.51 BRL` | `487` đơn | `569` item (`105.32 BRL/item`)
  - `2018-05-16`: `55,562.13 BRL` | `351` đơn | `400` item (`138.91 BRL/item`)
  - `2018-08-06`: `53,475.41 BRL` | `363` đơn | `421` item (`127.02 BRL/item`)
  - `2018-05-07`: `52,726.03 BRL` | `363` đơn | `409` item (`128.91 BRL/item`)
  - `2018-05-14`: `52,633.10 BRL` | `355` đơn | `404` item (`130.28 BRL/item`)
  - **Nhận định:** Giá trung bình mỗi item (`105.32`–`138.91 BRL`) hoàn toàn bình thường; các ngày này tăng cao do lượng đơn hàng tăng thực tế, không phải lỗi dữ liệu, do đó được giữ nguyên toàn bộ.

![Phân phối Histogram, KDE và Boxplot daily_delivered_revenue](eda/04_distribution_outliers.png)

---

## 5. Phân tích tự tương quan — Chuỗi gốc vs Chuỗi sai phân bậc nhất (Phần E)

Để tách bạch tự tương quan do **xu hướng và quán tính mức nền** khỏi **tín hiệu chu kỳ tuần**, ta tính ACF (tối đa 60 lag), PACF (tối đa 30 lag) kèm khoảng tin cậy 95% thống nhất giữa bảng số liệu và biểu đồ `plot_acf`/`plot_pacf` (`alpha = 0.05`: `plot_acf` dùng dải Bartlett 95% giãn theo lag từ `±0.0805` đến `±0.1139`; `plot_pacf` dùng chuẩn tắc $\pm z_{0.975}/\sqrt{593} = \pm 0.080486$, tương đương về mặt thống kê với ngưỡng xấp xỉ $\pm 1.96/\sqrt{593} = \pm 0.080488$ và cho cùng kết quả kiểm tra vượt ngưỡng ở mọi lag 1–30) và kiểm định Ljung-Box trên cả chuỗi gốc và chuỗi sai phân bậc nhất `revenue_diff = revenue.diff().dropna()`:

| Độ trễ (`lag`) | `ACF_gốc` | `ACF_sai_phân` (`vượt CI 95%`) | `PACF_gốc` | `PACF_sai_phân` (`vượt CI 95%`) | Ghi chú đối chiếu |
| :---: | ---: | :---: | ---: | :---: | :--- |
| `1` | `0.7443` | `-0.2721` (`True`) | `0.7443` | `-0.2721` (`True`) | Tự tương quan âm ngắn hạn sau sai phân |
| `2` | `0.6260` | `-0.1905` (`True`) | `0.1615` | `-0.2857` (`True`) | Cấu trúc ngắn hạn của chuỗi sai phân |
| `3` | `0.6046` | `-0.0354` (`False`) | `0.2157` | `-0.2114` (`True`) | `ACF_sai_phân` rơi vào trong CI 95% |
| `6` | `0.6012` | `0.0000` (`False`) | `0.2239` | `-0.2101` (`True`) | Lag liền trước chu kỳ tuần |
| **`7`** | **`0.6388`** | **`+0.2024` (`True`)** | `0.1799` | **`+0.0295` (`False`)** | `ACF_sai_phân` vượt CI 95%, nhưng `PACF_sai_phân` nhỏ (`0.0295`) |
| `8` | `0.5739` | `+0.0292` (`False`) | `-0.0562` | `+0.0647` (`False`) | Nằm trong CI 95% |
| **`14`** | **`0.5195`** | **`+0.2053` (`True`)** | `0.1086` | `+0.0629` (`False`) | Đỉnh chu kỳ 2 tuần vượt CI 95% ở ACF |
| **`21`** | **`0.4520`** | **`+0.1882` (`True`)** | `0.1077` | `+0.0230` (`False`) | Đỉnh chu kỳ 3 tuần vượt CI 95% ở ACF |
| **`28`** | **`0.4038`** | **`+0.1524` (`True`)** | `0.0532` | `-0.0061` (`False`) | Đỉnh chu kỳ 4 tuần vượt CI 95% ở ACF |
| `35 / 42 / 49 / 56` | `0.4151 / 0.4649 / 0.4645 / 0.4264` | `+0.1542 / +0.1387 / +0.1354 / +0.1941` (đều `True`) | — | — | Bội số của 7 duy trì vượt CI 95% đến tuần 8 |

- **Kiểm định Ljung-Box** (kiểm định tự tương quan tổng thể, không phải kiểm định riêng cho mùa vụ tuần):
  - Chuỗi gốc: `lag 7 = 1,655.13` (`p = 0.0`), `lag 14 = 2,695.62` (`p = 0.0`), `lag 28 = 3,958.45` (`p = 0.0`).
  - Chuỗi sai phân bậc 1: `lag 7 = 107.30` (`p = 3.34e-20`), `lag 14 = 146.14` (`p = 4.24e-24`), `lag 28 = 209.46` (`p = 1.10e-29`).
- **Diễn giải chặt chẽ:**
  - Chuỗi gốc có tự tương quan mạnh (`0.40–0.74`) chịu chi phối lớn từ xu hướng tăng.
  - Sau khi sai phân bậc 1, chuỗi sai phân vẫn còn cấu trúc tự tương quan (Ljung-Box bác bỏ giả thuyết nhiễu trắng tổng thể).
  - Các bội số của 7 trên `ACF_sai_phân` (`7: 0.2024`, `14: 0.2053`, `21: 0.1882`, `28: 0.1524`) đều vượt dải khoảng tin cậy 95% và tạo tín hiệu đáng chú ý hỗ trợ giả thuyết chu kỳ tuần; tuy nhiên điều này **không** tự động chứng minh mùa vụ tuần (nhất là khi `PACF_sai_phân` tại `lag 7` chỉ đạt `0.0295`), nên cần kiểm chứng tiếp thông qua hiệu năng dự báo thực nghiệm ở các Task sau.

![Đối chiếu ACF và PACF giữa chuỗi gốc và chuỗi sai phân bậc 1 kèm khoảng tin cậy 95%](eda/05_acf_pacf.png)

---

## 6. Kiểm tra tính dừng — Augmented Dickey-Fuller (Phần F)

Kiểm định giả thuyết $H_0$: chuỗi có nghiệm đơn vị (unit root) trên các thiết lập thành phần deterministic khác nhau:

| Chuỗi kiểm định | Thành phần deterministic | `ADF_statistic` | `p-value` | `lags_used` | `nobs` | Critical Values (`1%` / `5%` / `10%`) | Diễn giải |
| :--- | :---: | ---: | ---: | ---: | ---: | :---: | :--- |
| Chuỗi gốc (`constant`) | `c` | `-3.0275` | `0.032405` | 15 | 578 | `-3.4417` / `-2.8666` / `-2.5694` | Bác bỏ $H_0$ ở mức 5%, chưa đủ cơ sở bác bỏ ở 1% |
| Chuỗi gốc (`constant + trend`) | `ct` | `-5.2413` | `7.3136e-05` | 15 | 578 | `-3.9745` / `-3.4181` / `-3.1315` | Bác bỏ $H_0$ ở cả 1% và 5% |
| Sai phân bậc 1 (`constant`) | `c` | `-8.0910` | `1.3783e-12` | 19 | 573 | `-3.4418` / `-2.8666` / `-2.5695` | Bằng chứng mạnh về tính dừng ($p = 1.38 \times 10^{-12}$) |

- **Diễn giải chính xác & Giới hạn:**
  - Với mô hình ADF chỉ có `constant`, `p-value = 0.0324` bác bỏ giả thuyết nghiệm đơn vị ở mức ý nghĩa 5%, nhưng **chưa đủ cơ sở bác bỏ ở mức 1%**.
  - Khi bổ sung thành phần xu hướng (`constant + trend`), kết quả tiếp tục bác bỏ giả thuyết nghiệm đơn vị ($p = 7.31 \times 10^{-5}$).
  - Chuỗi sai phân bậc 1 cho bằng chứng mạnh hơn rõ rệt về tính dừng theo kiểm định ADF ($p = 1.38 \times 10^{-12}$).
  - Do đó, kết luận về tính dừng của chuỗi gốc **phụ thuộc vào cách thiết lập thành phần deterministic** và có thể chịu ảnh hưởng từ xu hướng tăng trưởng cũng như sự thay đổi cấu trúc giai đoạn 2017–2018; không kết luận giản lược rằng chuỗi gốc chắc chắn dừng hay chắc chắn không dừng.
  - **Lưu ý cho các Task sau:** Không suy luận rằng mọi mô hình Machine Learning đều bắt buộc phải sai phân dữ liệu; việc thiết kế biến trễ (`lag`), `rolling statistics` hoặc biến đổi mục tiêu sẽ được đánh giá thực nghiệm ở Task 05 và các Task mô hình hóa sau.

---

## 7. Kiểm tra độ nhạy phạm vi thời gian: Phương án A vs Phương án B (Phần G)

So sánh tập chính thức **A (`2017-01-05`–`2018-08-21`)** với tập mở rộng phân tích phụ **B (`2017-01-05`–`2018-08-29`, gồm thêm 681 đơn `delivered`)** trong [sensitivity_A_vs_B.csv](eda/sensitivity_A_vs_B.csv):

| Chỉ số so sánh | Phương án A (`..08-21`) | Phương án B (`..08-29`) | Chênh lệch / Nhận xét |
| :--- | ---: | ---: | :--- |
| Số ngày | `594` | `602` | `+8` ngày |
| Tổng doanh thu (`BRL`) | `13,105,072.33` | `13,181,027.13` | `+75,954.80 BRL` (`+0.58%`) |
| Mean (`BRL`) | `22,062.41` | `21,895.39` | `-167.02 BRL` |
| Median (`BRL`) | `20,493.47` | `20,314.26` | `-179.21 BRL` |
| Std (`BRL`) / CV (%) | `12,176.84` / `55.19%` | `12,200.77` / `55.72%` | Tăng nhẹ độ phân tán |
| **Trung bình 7 ngày cuối (`BRL`)** | **`31,619.34`** | **`7,958.22`** | **Giảm `-74.83%`** do sụt giảm cuối kỳ |
| **Doanh thu ngày cuối (`BRL`)** | **`26,274.06`** | **`1,546.04`** | Rơi xuống đáy thấp bất thường |
| `ACF(1)` / `ACF(7)` / `ACF(14)` / `ACF(28)` | `0.7443` / `0.6388` / `0.5195` / `0.4038` | `0.7459` / `0.6221` / `0.4936` / `0.3821` | Tự tương quan chu kỳ 7, 14, 28 suy yếu |

![So sánh phần đuôi chuỗi doanh thu giữa Phương án A và B](eda/06_sensitivity_tail_A_vs_B.png)

- **Nhận xét khách quan:** **681 đơn giao thành công trong giai đoạn `22–29/08/2018` là giao dịch thực tế**, không phải dữ liệu lỗi và không bị xóa khỏi dữ liệu gốc. Tuy nhiên, doanh thu và số đơn giảm mạnh liên tục ở phần đuôi (TB 7 ngày cuối tụt từ `31,619.34 BRL` xuống `7,958.22 BRL`, ngày `29/08` còn `1,546.04 BRL`), sau đó không còn đơn giao thành công đến hết dữ liệu CSV (`17/10/2018`). Đây có thể là dấu hiệu phần đuôi bị kiểm duyệt phải (**right-censoring**) hoặc dữ liệu trích xuất cuối kỳ chưa phản ánh đầy đủ các đơn hàng. Vì vậy, giữ **Phương án A** (`2017-01-05` đến `2018-08-21`) làm phạm vi phân tích chính là hợp lý để tránh đưa đoạn suy giảm bất thường vào cửa sổ đánh giá dự báo; Phương án B chỉ dùng để phân tích độ nhạy.

---

## 8. Tổng kết và định hướng Task 05

1. **Tổng hợp các tín hiệu chính:** Chuỗi có xu hướng tăng trưởng mạnh trong 2017 và đi ngang ở nền cao năm 2018; kiểm định Wald đồng thời trên cả hai mô hình HAC (tuyến tính và phân đoạn `2018-01-01`) khẳng định khác biệt tổng thể theo thứ trong tuần, với **Thứ 5, Thứ 7 và Chủ Nhật** còn ý nghĩa sau hiệu chỉnh Holm-Bonferroni (`p_Holm < 0.005`), còn **Thứ 6** không còn ý nghĩa sau hiệu chỉnh Holm (`p_Holm ~ 0.137–0.143`); cấu trúc `ACF_sai_phân` vượt khoảng tin cậy 95% tại `lag 7, 14, 21, 28` hỗ trợ giả thuyết chu kỳ tuần (dù `PACF_sai_phân(7) = 0.0295` nhỏ); phân phối lệch phải (`skew = 2.24`, `CV = 55.19%`) với 6 đỉnh hợp lệ theo IQR (nổi bật là Black Friday `2017-11-24`).
2. **Định hướng Feature Engineering (Task 05 — chưa tạo trong Task 04):**
   - *Calendar features:* `day_of_week`, `is_weekend`, `day_of_month`, `month`, `week_of_year`, mã hóa chu kỳ `sin`/`cos`.
   - *Lag features:* `lag_1`, `lag_2`, `lag_3`, `lag_7`, `lag_14`, `lag_21`, `lag_28` (đảm bảo không rò rỉ dữ liệu trong dự báo đa bước 14 ngày).
   - *Rolling statistics (chỉ tính trên giá trị quá khứ trước mốc dự báo):* `rolling_mean_7`, `rolling_std_7`, `rolling_mean_14`, `rolling_mean_28`, `rolling_median_7`.
   - *Thử nghiệm biến đổi mục tiêu:* Có cơ sở để **thử nghiệm đối chiếu** `log1p(y)` hoặc sai phân trên tập validation ở các task sau nhằm xử lý độ lệch phải và phương sai thay đổi theo quy mô, luôn quy đổi về đơn vị `BRL` để so sánh công bằng trên `MAE`, `RMSE`, `sMAPE`; không mặc định mọi mô hình ML đều phải sai phân.
3. **Giới hạn cần lưu ý:** Độ dài ~19,5 tháng chỉ có 1 mùa Black Friday; **Daily Delivered Revenue** là giá trị hàng hóa được phân bổ hồi cứu theo ngày đặt hàng (không phải doanh thu kế toán và không quan sát đầy đủ tại thời điểm đặt mua); thiếu biến ngoại sinh về chiến dịch khuyến mãi.
