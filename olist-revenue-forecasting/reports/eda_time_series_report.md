# Báo cáo Phân tích Khám phá & Chẩn đoán Chuỗi thời gian (EDA Report) — Task 04

**Đề tài:** Nghiên cứu và ứng dụng các mô hình học máy trong dự báo doanh thu thương mại điện tử  
**Dữ liệu:** `data/synthetic/processed/daily_delivered_revenue.csv` (`1,826` ngày, `2021-01-01` đến `2025-12-31`)  
**Notebook nguồn:** [notebooks/04_eda_time_series_diagnostics.ipynb](file:///D:/Filehoc/beehexa/olist-revenue-forecasting/notebooks/04_eda_time_series_diagnostics.ipynb)  
**Biểu đồ:** `reports/eda/01..08_*.png`

---

## 1. Phân phối, Xu hướng và Mùa vụ 5 năm (`2021–2025`)

- **Phân phối:** Trung bình `238.98M VND/ngày`, trung vị `224.25M VND/ngày`, độ lệch chuẩn `95.31M VND/ngày` (`CV = 39.88%`), lệch phải vừa phải (`Skewness = 1.0279`, `Kurtosis = 2.3402`).
- **Xu hướng đa chế độ (`2021–2025`):**
  - Hồi quy OLS toàn kỳ 5 năm ghi nhận độ dốc trung bình `+0.10M VND/ngày` (`+95,653.36 VND/ngày`, $R^2 = 0.2800$, $p = 2.680\times 10^{-132}$).
  - Xét theo từng năm, chuỗi trải qua pha mở rộng năm 2021 (`193.14M VND/ngày`), **điều chỉnh giảm lưu lượng đơn năm 2022** (`155.25 -> 152.96 đơn/ngày`, OLS nội năm chậm lại về `+0.04M VND/ngày`), phục hồi 2023 (`215.92M VND/ngày`), tăng trưởng bền vững 2024 (`268.21M VND/ngày`) và đạt nền cao 2025 (`320.50M VND/ngày`, chững nhẹ nửa cuối năm).
- **Chu kỳ theo thứ trong tuần (`260–261` quan sát/thứ):** Thứ Hai–Thứ Sáu đạt bình quân `247.33M – 274.92M VND` (Thứ Sáu cao nhất `274.92M VND`), trong khi Thứ Bảy (`190.36M VND`) và Chủ Nhật (`192.63M VND`) giảm rõ rệt (`Joint Wald test` HAC `maxlags=7`: $F = 492.1885$, $p = 4.049\times 10^{-103}$).
- **Mùa vụ năm & Tết Nguyên Đán trên 5 chu kỳ (`2021–2025`):** Giai đoạn cao điểm Th11–12 đạt trung bình `297.47M VND/ngày` so với `211.67M VND/ngày` trong Th1–2 (**tỷ lệ `1.41x`**). Vùng trũng đầu năm gắn với Tết Nguyên Đán dịch chuyển theo lịch âm (`min = 45.23M VND` ngày `2021-02-13`, `45.94M VND` ngày `2023-01-23`), còn các đợt khuyến mãi (`is_promo_period = 1`) có doanh thu trung bình cao hơn `+40.74%` (`+45.29%` theo trung vị) so với ngày thường.

---

## 2. Tự tương quan (ACF/PACF) và Kiểm định Tính dừng (ADF / KPSS)

- **ACF chuỗi gốc:** `lag 1 = 0.5349`, `lag 7 = 0.4679`, `lag 14 = 0.4837`, `lag 21 = 0.4572`, `lag 28 = 0.4507` — suy giảm chậm do đồng thời chứa xu hướng dài hạn và tính chu kỳ.
- **ACF chuỗi sai phân bậc 1 (`revenue.diff()`):** `lag 1 = -0.3618`, nhưng các bội số của 7 giữ giá trị dương rõ nét (`lag 7 = 0.1790`, `lag 14 = 0.2466`, `lag 21 = 0.2210`, `lag 28 = 0.1829`), xác nhận bằng chứng trực tiếp của chu kỳ tuần ngay cả sau khi khử xu hướng bậc nhất.
- **Phân rã `period = 7`:** Phần dư dạng cộng (`Additive`) chiếm `35.46%` tổng phương sai chuỗi; dạng nhân (`Multiplicative`) có độ lệch chuẩn phần dư toàn kỳ `0.2261`.
- **Kiểm định tính dừng:**
  - Trên chuỗi gốc: `ADF(regression="c")` = `-2.7560` ($p = 0.0648$, chưa bác bỏ nghiệm đơn vị ở mức 5% khi không đưa trend); `ADF(regression="ct")` = `-5.4067` ($p = 3.51\times 10^{-5}$); `KPSS(c)` = `5.0282` ($p \le 0.01$) và `KPSS(ct)` = `0.6075` ($p \le 0.01$) đều bác bỏ tính dừng.
  - Trên chuỗi sai phân bậc 1: `ADF(c)` = `-13.8013` ($p = 8.56\times 10^{-26}$) khẳng định tính dừng mạnh.

---

## 3. Hàm ý cho Feature Engineering & Mô hình hóa

1. Cần kết hợp thông tin xu hướng/mức nền trượt (`time_idx`, rolling `7/14/28` ngày) với chu kỳ tuần (`day_of_week`, `sin/cos`, `is_weekend`, lag `7, 14, 21, 28`) và chỉ báo chuyển pha lịch tháng/quý.
2. Vì chuỗi Test năm 2025 bao trùm trọn chu kỳ năm (từ Tết đến cao điểm Q4 và pha chững cuối năm), việc đánh giá mô hình được thực hiện trên `26` cửa sổ 14 ngày không chồng lấn để kiểm tra tính ổn định qua mọi mùa vụ.
