# Báo cáo Feature Engineering & Supervised Dataset Construction (Task 05)

> **Phạm vi:** Tài liệu mô tả toàn bộ quá trình xây dựng đặc trưng chuỗi thời gian từ [daily_delivered_revenue.csv](../data/processed/daily_delivered_revenue.csv) thành tập học có giám sát [supervised_features.csv](../data/features/supervised_features.csv) thông qua [build_features.py](../src/features/build_features.py) và notebook [05_feature_engineering.ipynb](../notebooks/05_feature_engineering.ipynb). Không thực hiện chuẩn hóa (scaling), biến đổi mục tiêu (`log`), chia train/test hay huấn luyện mô hình trong Task 05.

---

## 1. Mục tiêu (Objective)

Chuyển đổi chuỗi thời gian doanh thu hàng hóa hàng ngày (`daily_delivered_revenue`) thành tập dữ liệu dạng bảng có giám sát không bị rò rỉ dữ liệu, sẵn sàng cho chiến lược dự báo đa bước 14 ngày ở các Task 06–08.

---

## 2. Dữ liệu đầu vào (Input Dataset)

- **Nguồn:** `data/processed/daily_delivered_revenue.csv` (được nghiệm thu ở Task 03–04)
- **Kích thước:** **594 dòng × 4 cột** (`date`, `daily_delivered_revenue`, `daily_order_count`, `daily_item_count`)
- **Khoảng thời gian:** `2017-01-05` đến `2018-08-21` (tần suất `D`, `0` ngày doanh thu bằng 0)
- **Tổng / Trung bình target (`BRL`):** `13,105,072.33 BRL` / `22,062.41 BRL/ngày`
- **Lưu ý loại trừ:** Hai cột chẩn đoán `daily_order_count` và `daily_item_count` **không** được đưa vào tập predictor vì chưa xác định được khả năng quan sát các biến này tại thời điểm dự báo.

---

## 3. Chiến lược dự báo (Forecasting Strategy)

Áp dụng chiến lược **Recursive One-step-ahead Forecasting** cho tầm dự báo `14` ngày (`forecast_horizon = 14`):
- Mỗi dòng trong `supervised_features.csv` tương ứng với một ngày cần dự báo $d$, trong đó `daily_delivered_revenue` là mục tiêu tại ngày $d$ còn mọi đặc trưng lịch sử chỉ dùng dữ liệu từ $d-1$ trở về trước.
- Khi dự báo nhiều bước $t+1, \dots, t+14$ ở các Task sau, dự báo $\hat{y}_{t+1}$ sẽ được nối vào chuỗi lịch sử tạm thời để tái tạo đặc trưng cho $t+2$, lặp lại cho đến đủ 14 ngày mà không dùng giá trị thực tế tương lai.

---

## 4. Các nhóm đặc trưng và định nghĩa (Feature Groups & Definitions)

Tổng cộng tạo **30 đặc trưng** thuộc **4 nhóm**:

1. **Lag features (`7` đặc trưng):**
   - `revenue_lag_1`, `revenue_lag_2`, `revenue_lag_3`, `revenue_lag_7`, `revenue_lag_14`, `revenue_lag_21`, `revenue_lag_28`
   - Nắm bắt quán tính ngắn hạn (`1–3` ngày) và cấu trúc lặp theo tuần (`7, 14, 21, 28` ngày).
2. **Rolling statistical features (`12` đặc trưng):**
   - Với mỗi cửa sổ $w \in \{7, 14, 28\}$ ngày: `revenue_rolling_mean_{w}`, `revenue_rolling_std_{w}`, `revenue_rolling_min_{w}`, `revenue_rolling_max_{w}`.
   - Luôn dịch lùi 1 ngày (`.shift(1)`) trước khi áp dụng cửa sổ trượt với `min_periods=w` (không điền thiếu bằng `min_periods=1`).
3. **Calendar features (`10` đặc trưng):**
   - Cơ bản (`6`): `day_of_week` (`0–6`), `is_weekend` (`0/1`), `day_of_month` (`1–31`), `month` (`1–12`), `quarter` (`1–4`), `day_of_year` (`1–365`).
   - Mã hóa chu kỳ (`4`): `day_of_week_sin`, `day_of_week_cos`, `month_sin`, `month_cos`.
   - Không tạo biến holiday hay Black Friday vì chuỗi chỉ quan sát 1 mùa Black Friday và chưa có lịch lễ xác nhận.
4. **Time index (`1` đặc trưng):**
   - `time_idx`: chỉ số nguyên tăng dần từ `0` tại ngày đầu tiên của main period (`2017-01-05 -> 0`, `2017-01-06 -> 1`, ..., `2018-08-21 -> 593`).

---

## 5. Công thức đặc trưng (Feature Formulas)

- **Lag:**
  $$\text{revenue\_lag\_}k(d) = y(d - k), \quad k \in \{1, 2, 3, 7, 14, 21, 28\}$$
- **Rolling statistics (trên chuỗi đã dịch `.shift(1)`):**
  $$\text{revenue\_rolling\_agg\_}w(d) = \text{agg}\big(y(d-w), y(d-w+1), \dots, y(d-1)\big), \quad w \in \{7, 14, 28\}$$
  trong đó $\text{agg} \in \{\text{mean}, \text{std (ddof=1)}, \text{min}, \text{max}\}$.
- **Cyclical calendar encoding:**
  $$\sin\left(\frac{2\pi x}{\text{period}}\right), \quad \cos\left(\frac{2\pi x}{\text{period}}\right)$$
  với $\text{period} = 7$ cho `day_of_week` và $\text{period} = 12$ cho `month`.

---

## 6. Số lượng đặc trưng được tạo

- Lag features: **7**
- Rolling statistical features: **12**
- Calendar features: **10**
- Time index: **1**
- **Tổng số feature columns:** **30**
- Cộng thêm `1` cột ngày (`order_purchase_timestamp`) và `1` cột mục tiêu (`daily_delivered_revenue`) → tổng số cột của CSV đầu ra là **32 cột**.

---

## 7. Kích thước dữ liệu trước và sau Feature Engineering

| Giai đoạn | Số dòng | Số cột | Phạm vi ngày |
| :--- | ---: | ---: | :--- |
| Trước Feature Engineering (`daily_delivered_revenue.csv`) | `594` | `4` | `2017-01-05` → `2018-08-21` |
| Sau Feature Engineering (`supervised_features.csv`) | **`566`** | **`32`** | **`2017-02-02` → `2018-08-21`** |

---

## 8. Số dòng bị loại do thiếu lịch sử (Warmup Removal)

- **Số dòng bị loại:** **28 dòng** (`2017-01-05` đến `2017-02-01`, `time_idx` `0..27`).
- **Nguyên nhân:** Độ trễ và cửa sổ trượt dài nhất là `28` ngày (`revenue_lag_28` và `revenue_rolling_*_28`), nên ngày đầu tiên có đủ toàn bộ lịch sử `[d-28, ..., d-1]` là **`2017-02-02`** (`594 - 28 = 566` dòng). Không sử dụng `min_periods=1` để giữ quy tắc đồng nhất và tránh nhiễu ở đầu chuỗi.

---

## 9. Kiểm tra chống Data Leakage (Leakage Prevention Tests)

1. **Perturbation Test tại ngày $d = \text{2018-03-15}$ và các ngày $\ge d$:**
   - Nhân `daily_delivered_revenue` lên `10x + 99,999` tại toàn bộ các ngày từ `2018-03-15` đến cuối chuỗi trong bản sao bộ nhớ riêng, chạy lại `build_supervised_dataset`.
   - **Kết quả:** Sai lệch tối đa trên tất cả `30` đặc trưng tại `2018-03-15` là **`0.0`** → `[PASS]` (không có rò rỉ hiện tại hoặc tương lai).
2. **Sensitivity Test tại ngày $d - 1 = \text{2018-03-14}$:**
   - Cộng `+50,000.00 BRL` vào target ngày `2018-03-14` trong bản sao thử nghiệm.
   - **Kết quả:** `revenue_lag_1` tại `2018-03-15` thay đổi chính xác **`50,000.00 BRL`** → `[PASS]`.
3. **Đối chiếu tính toán thủ công trên 3 ngày mẫu (`2017-02-02`, `2017-11-25`, `2018-08-21`):**
   - Tất cả `7` lags và `12` rolling statistics đối chiếu trực tiếp từ `daily_delivered_revenue.csv` đạt sai số **`< 1e-9`** → `[PASS]`.
4. **Kiểm tra cột loại trừ:** Đã xác nhận `daily_order_count`, `daily_item_count`, `freight_value`, `payment_value`, `order_id`, `customer_id` đều không có mặt trong `supervised_features.csv`.

---

## 10. Kiểm tra chất lượng dữ liệu (Data Quality Checks)

Trên file đã lưu `data/features/supervised_features.csv` (**566 dòng × 32 cột**):
- **Duplicate dates:** `0`
- **Missing values:** `0` (trên toàn bộ 32 cột)
- **Infinite values:** `0`
- **Thứ tự & liên tục:** Tăng dần nghiêm ngặt và liên tục hằng ngày từ `2017-02-02` đến `2018-08-21` (`True & True`).
- **Khoảng giá trị đặc trưng chính:**
  - `time_idx`: `28` → `593` (`int64`)
  - `daily_delivered_revenue`: `3,564.83` → `149,916.58` BRL (`float64`)
  - `revenue_lag_1`: `3,564.83` → `149,916.58` | `revenue_lag_28`: `396.90` → `149,916.58`
  - `revenue_rolling_mean_7`: `5,879.33` → `61,567.57` | `revenue_rolling_mean_28`: `4,262.04` → `38,298.59`
  - Calendar features: `day_of_week` (`0–6`), `is_weekend` (`0–1`), `day_of_month` (`1–31`), `month` (`1–12`), `quarter` (`1–4`), `day_of_year` (`1–365`), các biến `sin`/`cos` nằm trong `[-1.0, 1.0]`.

---

## 11. Giới hạn (Limitations)

1. **Bản chất hồi cứu của target:** `daily_delivered_revenue` được xác định hồi cứu theo trạng thái `delivered` gắn với ngày đặt hàng `order_purchase_timestamp`, không phải doanh thu kế toán và không quan sát đầy đủ ngay tại thời điểm đặt hàng.
2. **Độ dài dữ liệu:** `566` dòng sau warmup (~18,6 tháng quan sát thực tế làm target) chỉ chứa một mùa Black Friday (`2017-11`), nên các đặc trưng lịch theo năm (`month`, `quarter`, `day_of_year`) cần được đánh giá thận trọng trên tập kiểm thử thời gian.
3. **Chưa scale & chưa mô hình hóa:** Chưa thực hiện chuẩn hóa (Ridge sẽ cần `StandardScaler` fit chỉ trên train trong Pipeline) và chưa thử nghiệm hàm biến đổi target.
4. **Tích lũy sai số trong dự báo đệ quy:** Dự báo 14 ngày theo chiến lược recursive phụ thuộc chất lượng các bước dự báo trung gian $t+1 \dots t+13$.

---

## 12. Tóm tắt (Summary)

Task 05 đã thiết kế và kiểm chứng hoàn chỉnh **30 đặc trưng** (7 lag, 12 rolling đã `shift(1)`, 10 calendar, 1 `time_idx`) trong [build_features.py](../src/features/build_features.py) và xuất bộ dữ liệu sạch [supervised_features.csv](../data/features/supervised_features.csv) (`566 × 32`, `2017-02-02` đến `2018-08-21`), vượt qua toàn bộ kiểm tra data leakage và chất lượng. Sẵn sàng chuyển sang **Task 06 — Temporal Split & Baseline Forecasting** khi có yêu cầu.
