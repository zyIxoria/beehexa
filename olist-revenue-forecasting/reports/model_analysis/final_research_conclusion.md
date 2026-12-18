# Kết luận Nghiên cứu Cuối cùng (Final Research Conclusion) — NovaCommerce V2

**Đề tài:** Nghiên cứu và ứng dụng các mô hình học máy trong dự báo doanh thu thương mại điện tử  
**Chiến lược:** Direct Multi-Output Forecasting (`horizon = 14` ngày liên tiếp)  
**Bộ dữ liệu thực nghiệm duy nhất:** Synthetic / Simulated Dataset **NovaCommerce V2** (`2021-01-01` đến `2025-12-31`, `1,826` ngày, đơn vị VND, `random_seed = 42`).

*(Mọi giá trị VND trình bày theo triệu VND `M` làm tròn 2 chữ số thập phân; tệp CSV gốc giữ nguyên độ chính xác đầy đủ.)*

---

## 1. Trả lời 7 Câu hỏi Nghiên cứu Trọng tâm

1. **Hiệu năng tổng thể và tính nhất quán Validation vs Test:**  
   Khi đánh giá trên hai chu kỳ năm đầy đủ (`26` Validation folds năm 2024 và `26` Test windows năm 2025), **`XGBoost Regressor` (`MultiOutputRegressor`, `max_depth = 2`) đạt hiệu năng điểm tốt nhất ở cả Validation (`57.13M`) lẫn Test (`68.33M` MAE, `93.03M` RMSE, `22.99%` MAPE, `21.75%` sMAPE)**, giảm **`32.05%`** MAE so với `Naive` (`100.56M`) và **`29.07%`** so với `Seasonal Naive` (`96.34M`). Xét kiểm định cấp khối trên `26` windows kèm hiệu chỉnh Holm-Bonferroni, `XGBoost` vượt `Random Forest` (`72.39M`) có ý nghĩa thống kê ($p = 0.0061$, $p_{\text{holm}} = 0.0184$), còn trước **`Ridge Regression` (`71.65M`)** sự chênh lệch chưa đạt ý nghĩa thống kê ($p = 0.0594$, $p_{\text{holm}} = 0.1187$, Moving-Block CI chứa `0`, Cluster CI `[-6.46M, -0.31M]`), nên chưa đủ cơ sở tuyên bố `XGBoost` vượt trội thống kê tuyệt đối.
2. **Vì sao `Ridge Regression` bám sát và vượt nhẹ `Random Forest` trên Test 2025?**  
   Dù xếp #3 trên Validation (`59.48M`), `Ridge` giữ sai số tăng chậm (`MAE gap = +20.47%`) và đạt `71.65M` trên Test, nhỉnh hơn `Random Forest` (`72.39M`, `gap = +25.21%`) nhờ tận dụng ổn định cặp `rolling_features` (`41.39%`) và `origin_calendar_features` (`31.96%`). Sự khác biệt `Ridge vs Random Forest` (`-0.74M`) không có ý nghĩa thống kê ($p = 0.6171$).
3. **Những điều kiện gây sai số lớn nhất:**  
   - **Các ngày khuyến mãi không quan sát trước (`31/364` ngày Test):** `MAE` tăng gấp `~2.3x` (`140.40M–153.74M` so với `61.62M–65.15M` ngày thường), đỉnh điểm là `2025-11-12` (`913.56M`, sai số `-563.96M`).  
   - **Dịch chuyển Tết Nguyên Đán theo âm lịch (`2025-01-29`):** Gây dự báo thừa `+237.54M` khi chỉ dùng lịch dương lịch trong đặc trưng.
4. **Thiên hướng dự báo thiếu / thừa:**  
   Cả 3 mô hình ML có xu hướng **dự báo thiếu nhẹ** ở tổng thể (`ME = -17.99M` đến `-25.25M`), phần lớn dồn vào các ngày khuyến mãi (`83.87%–90.32%` số ngày promo bị dự báo thiếu `~128.87M–135.70M`). Trên `333` ngày thường, `XGBoost` gần như không thiên lệch (`ME = -7.67M`).
5. **Những đặc trưng đóng góp lớn nhất:**  
   Trên chuỗi 5 năm đa chế độ, khi xét theo phân rã cấu trúc (`|coef|`, impurity, gain), cả 3 mô hình đều đặt **thống kê trượt 14–28 ngày** làm nhóm dẫn đầu (`rolling_features` chiếm `41.39%–51.68%`, đứng đầu là `revenue_roll_mean_28` và `revenue_roll_mean_14`). Khi đo bằng **Permutation Importance thống nhất trên Validation 2024** (`n_repeats=15`), các đặc trưng lịch độc lập (`origin_day_of_week`, `origin_is_weekend`, `sin/cos`, `origin_week_of_year`) gây suy giảm MAE đơn biến lớn nhất (`+1.41M` đến `+6.23M`) vì không có biến thay thế tương đương như nhóm rolling cộng tuyến. Ở phần dư hậu dự báo `h=1` (`26` gốc cách đều 14 ngày), `0/8` lag vượt ngưỡng Bartlett (`±0.384`) cho cả `XGBoost` và `Ridge`.
6. **Tính nhất quán của mức cải thiện so với baseline:**  
   Cả 3 mô hình ML thắng hai baseline rất nhất quán qua 4 mùa năm 2025: `XGBoost` thắng `Naive` trên `23/26` windows ($p = 3.28\times 10^{-6}$) và thắng `Seasonal Naive` trên `25/26` windows ($p = 1.49\times 10^{-7}$).
7. **Khuyến nghị mô hình theo ngữ cảnh vận hành:**  
   - **`XGBoost` (Direct per-horizon):** Lựa chọn ưu tiên hàng đầu nhờ sai số điểm thấp nhất (`68.33M` MAE, `93.03M` RMSE), bám sát mức nền trượt 14–28 ngày và vượt `Random Forest` có ý nghĩa thống kê ($p = 0.0061$).  
   - **`Ridge Regression`:** Lựa chọn tuyến tính rất cạnh tranh, tốc độ huấn luyện cực nhanh (`0.13s` trên 26 windows so với `27.14s` của `XGBoost`), hiệu năng trên Test không khác biệt thống kê rõ rệt so với `XGBoost` ($p = 0.0594$).

---

## 2. Công khai Giới hạn Nghiên cứu & Hướng Phát triển

1. **Dữ liệu mô phỏng (Synthetic Data):** Toàn bộ kết quả phản ánh mô phỏng NovaCommerce V2 (`random_seed = 42`) tạo bằng Python với sự hỗ trợ của AI, **không** phải dữ liệu thực tế của Beehexa hoặc một doanh nghiệp cụ thể.
2. **Chỉ tiêu hồi cứu (`daily_delivered_revenue`):** Là giá trị hàng hóa (không gồm phí ship) của đơn `delivered` và `paid` gán về `order_date`, không đồng nhất với doanh thu kế toán và chưa phản ánh độ trễ xác nhận giao hàng tại gốc dự báo.
3. **Thiếu thông tin khuyến mãi & âm lịch định trước:** Không đưa `is_promo_period` hay biến đếm ngược tới Tết Nguyên Đán vào 47 đặc trưng khiến các đỉnh Q4 và đáy Tết tạo ra sai số cực đại.
4. **Giới hạn diễn giải Importance & Thống kê:** Hệ số `Ridge`, feature importance và permutation importance không mang nghĩa nhân quả; permutation importance cho cả 3 mô hình trong Task 08 được tính theo phương án mô hình cố định tiền 2024 trên tập gốc năm 2024 (không đại diện cho độ ổn định qua 26 expanding folds, đồng thời `time_idx` bão hòa ở mức `0` trên mô hình cây); và sự chênh lệch `XGBoost` vs `Ridge` chưa đạt ý nghĩa thống kê sau kiểm định khối ($p = 0.0594$, $p_{\text{holm}} = 0.1187$).

**Hướng mở rộng đề xuất:** Bổ sung lịch khuyến mãi đã duyệt (`known future promo schedule`) và lịch âm (`days_to_lunar_new_year`) vào nhánh `future_calendar_features` cho từng horizon $h=1..14$, kết hợp dự báo khoảng tin cậy (Quantile / Conformal Direct Multi-Output).
