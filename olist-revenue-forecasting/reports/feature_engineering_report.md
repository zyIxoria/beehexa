# Báo cáo Feature Engineering & Supervised Dataset Construction (Task 05 — Synthetic-Only)

> **Đề tài:** *Nghiên cứu và ứng dụng các mô hình học máy trong dự báo doanh thu thương mại điện tử.*  
> **Dữ liệu đầu vào:** `data/synthetic/processed/daily_delivered_revenue.csv` (`731` ngày `2023-01-01` → `2024-12-31`, đơn vị `VND` `int64`)  
> **Dữ liệu đầu ra:** `data/synthetic/features/supervised_features.csv` (`690` mẫu × `62` cột) & `feature_metadata.json`  
> **Mã nguồn & Notebook:** [src/features/build_features.py](file:///D:/Filehoc/beehexa/olist-revenue-forecasting/src/features/build_features.py) và [notebooks/05_feature_engineering.ipynb](file:///D:/Filehoc/beehexa/olist-revenue-forecasting/notebooks/05_feature_engineering.ipynb)

---

## 1. Chiến lược Forecasting được chọn: Direct Multi-Output Forecasting

### 1.1. Cơ chế & Lý do lựa chọn
- **Định nghĩa mẫu:** Tại mỗi `forecast_origin` ngày $t$, mô hình nhận vector đặc trưng $X_t$ (`47` cột tính từ dữ liệu $\le t$ và thông tin lịch tất định của $[t+1, t+14]$) để dự báo **đồng thời** $14$ giá trị doanh thu tương lai:
  $$Y_t = \big[\text{target\_horizon\_01}(t), \dots, \text{target\_horizon\_14}(t)\big] = \big[y_{t+1}, \dots, y_{t+14}\big]$$
- **Ưu điểm so với Recursive One-step-ahead:** Loại bỏ hoàn toàn hiện tượng tích lũy sai số (error accumulation) qua $14$ bước lặp và tránh việc các rolling statistics (`std/min/max`) bị bóp méo bởi giá trị dự báo điểm làm mượt.
- **Đánh giá tương thích với các mô hình dự kiến ở Task 06:**
  - `Naive Forecast` & `Seasonal Naive Forecast`: baseline trực tiếp từ $y_t$ và chu kỳ 7 ngày gần nhất $[y_{t-6} \dots y_t]$.
  - `Ridge Regression` (`Pipeline` với `StandardScaler` fit độc lập trên Train của từng fold): hỗ trợ **native multi-output** `(n_samples, 14)`, học $14$ siêu phẳng tuyến tính cho từng horizon từ cùng không gian đặc trưng chuẩn hóa.
  - `Random Forest Regressor`: hỗ trợ **native multi-output** `(n_samples, 14)` theo tiêu chuẩn MSE trung bình trên cả $14$ bước (hoặc đối chiếu thêm với `MultiOutputRegressor` nếu cần tách cấu trúc cây riêng từng bước).
  - `XGBoost Regressor` (`3.4.1`): hỗ trợ **native multi-output** hoặc bọc `MultiOutputRegressor(XGBRegressor(...))` cho phép mỗi horizon học tập cây riêng phù hợp với đúng thứ trong tuần của bước $t+h$.

---

## 2. Thiết kế Feature Engineering (`47` Features / `5` Nhóm)

### 2.1. Nhóm `origin_calendar_features` (`14` cột)
Tính trực tiếp từ `forecast_origin = t`:
- `origin_day_of_week` (`0..6`), `origin_day_of_month` (`1..31`), `origin_month` (`1..12`), `origin_quarter` (`1..4`), `origin_week_of_year` (`1..53` theo ISO calendar).
- Cờ nhị phân: `origin_is_weekend`, `origin_is_month_start`, `origin_is_month_end`, `origin_is_quarter_start`, `origin_is_quarter_end`.
- Biến đổi tuần hoàn: `origin_day_of_week_sin/cos` ($\text{period}=7$), `origin_month_sin/cos` ($\text{period}=12$).

### 2.2. Nhóm `future_calendar_features` (`7` cột — tất định trên $[t+1, t+14]$)
Vì `origin_day_of_week` đã xác định duy nhất thứ của mọi bước $t+1 \dots t+14$, nhóm này bổ sung các đặc trưng chuyển giao tháng/quý đã biết trước tại $t$ mà không làm phình số chiều:
- `future_horizon_crosses_month` ($1$ nếu $\text{month}(t+14) \ne \text{month}(t)$)
- `future_horizon_has_month_start`, `future_horizon_has_month_end`, `future_horizon_has_quarter_start`, `future_horizon_has_quarter_end`
- `future_h_end_month_sin`, `future_h_end_month_cos` (pha tháng tại $t+14$).
- **Quy tắc chống rò rỉ:** Tuyệt đối **không** đưa `is_promo_period` vào tập feature vì lịch khuyến mãi tương lai chưa được giả định biết trước tại forecast origin.

### 2.3. Nhóm `lag_features` (`5` cột)
Quy ước neo tại `forecast_origin = t`: $\text{revenue\_lag\_}k(t) = y(t - k + 1)$ cho $k \in \{1, 7, 14, 21, 28\}$:
- `revenue_lag_1(t) = y(t)` (1 ngày trước `target_horizon_01`), `revenue_lag_7(t) = y(t - 6)` (cùng thứ tuần trước của $t+1$), `lag_14` ($t-13$), `lag_21` ($t-20$), `lag_28` ($t-27$).
- Không thêm `lag_35` để giữ nguyên thời gian warm-up `28` ngày (`2023-01-01` → `2023-01-28`), giúp `target_horizon_01` khởi đầu đúng ngày **`2023-01-29`** đã thống nhất.

### 2.4. Nhóm `rolling_features` (`14` cột)
Tính trên cửa sổ $w \in \{7, 14, 28\}$ kết thúc **đúng tại `t`** (`[t - w + 1, ..., t]`):
- `revenue_roll_mean_{w}`, `revenue_roll_std_{w}`, `revenue_roll_min_{w}`, `revenue_roll_max_{w}` ($3 \times 4 = 12$ cột).
- `revenue_roll_cv_7`, `revenue_roll_cv_28` ($\text{std}_w / \text{mean}_w$, phản ánh mức độ biến động tương đối quan sát từ Task 04).

### 2.5. Nhóm `trend_momentum_features` (`7` cột)
- `time_idx`: số ngày tính từ `2023-01-01` (`0` tại `2023-01-01`, `27` tại origin đầu tiên `2023-01-28`).
- `rev_pct_change_1d`: $(y_t - y_{t-1}) / y_{t-1}$; `rev_pct_change_7d`: $(y_t - y_{t-7}) / y_{t-7}$.
- `ma_diff_7_28` = $\text{mean}_7(t) - \text{mean}_{28}(t)$; `ma_ratio_7_28` = $\text{mean}_7(t) / \text{mean}_{28}(t)$.
- `momentum_7d` = $\text{mean}_7(t) - \text{mean}_7(t-7)$; `momentum_14d` = $\text{mean}_{14}(t) - \text{mean}_{14}(t-14)$.
- Không tính bất kỳ phép chuẩn hóa/scaling toàn cục nào trên toàn chuỗi; việc fit `StandardScaler` sẽ thực hiện cục bộ trong từng fold Train ở Task 06.

![Train Feature-Target Correlation](feature_engineering/01_train_feature_target_correlation.png)

---

## 3. Supervised Dataset & Temporal Validation Design

- **Kích thước thực tế (`supervised_features.csv`):** **`690` mẫu × `62` cột** (`1` `forecast_origin` + `47` feature columns + `14` target columns `target_horizon_01..14`).
- **Phạm vi `forecast_origin` hợp lệ:** **`2023-01-28` → `2024-12-17`** (`0` missing values, `0` infinite values, sắp xếp tăng dần đúng bước `1` ngày).
- **Bảo toàn mốc Split chính thức & Cơ chế Purge `14` ngày (`get_purged_train_mask`):**
  - Mọi mẫu huấn luyện tại fold có điểm đánh giá `eval_origin = O` bắt buộc thỏa `origin + 14 <= O` (tức **`origin <= O - 14 ngày`**), đảm bảo không có bất kỳ target window `[t+1, t+14]` nào cắt sang vùng Validation/Test:

| Giai đoạn | Fold / Window | Eval Origin | Eval Target Range | Purged Train Origins | Số mẫu Train | Max Train Target Date |
| :--- | :---: | :---: | :---: | :---: | ---: | :---: |
| **Validation** | Fold 1 | `2024-08-13` | `2024-08-14 -> 2024-08-27` | `2023-01-28 -> 2024-07-30` | 550 | `2024-08-13` |
| **Validation** | Fold 2 | `2024-08-27` | `2024-08-28 -> 2024-09-10` | `2023-01-28 -> 2024-08-13` | 564 | `2024-08-27` |
| **Validation** | Fold 3 | `2024-09-10` | `2024-09-11 -> 2024-09-24` | `2023-01-28 -> 2024-08-27` | 578 | `2024-09-10` |
| **Validation** | Fold 4 | `2024-09-24` | `2024-09-25 -> 2024-10-08` | `2023-01-28 -> 2024-09-10` | 592 | `2024-09-24` |
| **Validation** | Fold 5 | `2024-10-08` | `2024-10-09 -> 2024-10-22` | `2023-01-28 -> 2024-09-24` | 606 | `2024-10-08` |
| **Test Holdout** | Window 1 | `2024-10-22` | `2024-10-23 -> 2024-11-05` | `2023-01-28 -> 2024-10-08` | 620 | `2024-10-22` |
| **Test Holdout** | Window 2..5 | `2024-11-05`..`2024-12-17` | `2024-11-06 -> 2024-12-31` | `2023-01-28 -> 2024-12-03` | 634..676 | `2024-11-05`..`2024-12-17` |

*(Ghi chú: Vùng target của Train Fold 1 phủ chính xác `2023-01-29` → `2024-08-13`; Validation phủ `2024-08-14` → `2024-10-22`; Test Holdout phủ `2024-10-23` → `2024-12-31`. Toàn bộ mốc benchmark chính thức giữ nguyên `100%`.)*

---

## 4. Kết quả Leakage Tests (`tests/test_features_direct.py`)

Kiểm thử tự động xác nhận **12/12 yêu cầu chống rò rỉ dữ liệu** đều đạt (`7/7` test methods mới + `17/17` tests cũ = **`24/24` tests PASS**):
- `revenue_lag_1(t) == y(t)` và `revenue_lag_7(t) == y(t - 6)` khớp chính xác tại đầu, giữa và cuối chuỗi.
- `revenue_roll_mean_7(t)` và `revenue_roll_std_14(t)` khớp chính xác với $[t-6 \dots t]$ và $[t-13 \dots t]$.
- **Perturbation Leakage Test (cả trong `unittest` và Notebook 05):** Khi thay toàn bộ doanh thu sau `2024-08-13` thành `999,999,999,999` VND, sai khác tối đa trên toàn bộ `47` cột feature cho mọi `forecast_origin <= 2024-08-13` bằng **`0.0`**, trong khi `target_horizon_01` tại `2024-08-13` thay đổi theo đúng dữ liệu bị sửa.
- Không có target hay `is_promo_period` trong `feature_columns`; không có horizon nào thiếu trong `690` mẫu; các `forecast_origin` sắp xếp tăng dần đúng bước `1` ngày; `get_purged_train_mask` đảm bảo `max_target_date <= eval_origin` qua mọi fold Validation và Test.

---

## 5. Hạn chế và Giả định còn tồn tại

1. **Không sử dụng cờ khuyến mãi tương lai:** `is_promo_period` bị loại trừ hoàn toàn; do đó mô hình ở Task 06 chỉ có thể học hiệu ứng khuyến mãi gián tiếp qua dấu hiệu lịch (ngày đôi/tháng 11–12) hoặc biến động gần đây ở `lag`/`rolling`, có thể dẫn đến sai số lớn hơn trong những ngày sale lớn ở Q4 Test.
2. **Chi phí của Purge `14` ngày:** Vì không cho phép target window giao cắt với `eval_origin`, `13` origin cuối trước mỗi fold không được dùng để train ở fold đó (ví dụ Fold 1 dùng `550` origins thay vì `563` ngày đơn lẻ), tạo đánh đổi nhỏ giữa tính sạch leakage tuyệt đối và độ tươi dữ liệu 2 tuần sát `origin`.
3. **Tính tương thích của `train_models.py` cho Task 06:** Trong Task 05 chưa sửa `src/models/train_models.py` (hiện vẫn dùng cho pipeline đệ quy cũ); khi triển khai Task 06 cần bổ sung/cập nhật hàm huấn luyện Direct Multi-Output đọc từ `supervised_features.csv` và `get_purged_train_mask()`.
