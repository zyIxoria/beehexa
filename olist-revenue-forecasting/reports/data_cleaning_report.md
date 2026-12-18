# Báo cáo Data Cleaning & Daily Revenue Dataset Construction (Task 03)

> **Phạm vi:** Báo cáo tổng hợp quy trình làm sạch dữ liệu và xây dựng biến mục tiêu `daily_delivered_revenue` từ notebook [03_data_cleaning_revenue.ipynb](../notebooks/03_data_cleaning_revenue.ipynb). Dữ liệu CSV gốc trong `data/raw/` được giữ nguyên hoàn toàn.

---

## 1. Phạm vi thời gian được lựa chọn và lý do

### So sánh các phương án phạm vi

| Phương án | Ngày bắt đầu | Ngày kết thúc | Số ngày liên tục | Ngày doanh thu dương | Ngày không có đơn `delivered` | Doanh thu thấp nhất/ngày (BRL) | Tổng doanh thu (BRL) |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| 1. Toàn bộ dữ liệu CSV | `2016-09-04` | `2018-10-17` | 774 | 612 | 162 | 0.00 | 13,221,498.11 |
| 2. Ứng viên thô | `2017-01-01` | `2018-08-31` | 608 | 602 | 6 | 0.00 | 13,181,027.13 |
| 3. Toàn bộ ngày có giao dịch 2017–2018 | `2017-01-05` | `2018-08-29` | 602 | 602 | 0 | 396.90 | 13,181,027.13 |
| **4. Phạm vi ổn định được chọn** | **`2017-01-05`** | **`2018-08-21`** | **594** | **594** | **0** | **396.90** | **13,105,072.33** |

### Lý do lựa chọn `2017-01-05` đến `2018-08-21`
1. **Loại bỏ giai đoạn đầu thưa thớt (`2016-09-04` đến `2017-01-04`):** Giai đoạn cuối năm 2016 chỉ có 267 đơn `delivered` rải rác (`2016-09`: 1 đơn, `2016-10`: 265 đơn, `2016-11`: **0** đơn, `2016-12`: 1 đơn). Đầu năm 2017 từ `2017-01-01` đến `2017-01-04` vẫn có **0** đơn hàng; chuỗi giao dịch hằng ngày liên tục thực sự bắt đầu từ `2017-01-05` (32 đơn `delivered`).
2. **Loại bỏ giai đoạn cuối bị sụt giảm do cắt sổ thu thập & right-censoring (`2018-08-22` đến `2018-10-17`):**
   - Thời gian giao hàng thực tế của các đơn `delivered` có trung bình `12.56` ngày (trung vị `10.22` ngày, phân vị 95% là `29.27` ngày), và ngày đặt hàng có đơn `delivered` cuối cùng là `2018-08-29 15:00:37` (ngày giao cuối cùng trong CSV là `2018-10-17 13:22:46`).
   - Từ `2018-08-01` đến `2018-08-21`, số đơn `delivered`/ngày duy trì ở mức `1.055x`–`1.745x` so với trung vị cùng thứ của tháng 07/2018 (`193`–`363` đơn/ngày).
   - Từ **`2018-08-22`** trở đi, số lượng đơn đặt hàng và đơn `delivered` giảm dốc liên tục (`185` -> `142` -> `96` -> `69` -> `73` -> `66` -> `39` -> `11` đơn ngày `08-29`, tương ứng tỷ lệ so với trung vị tháng 07 giảm từ `0.718x` xuống `0.043x`), rồi đạt **0** đơn `delivered` từ `2018-08-30` đến `2018-10-17`. Nếu giữ giai đoạn suy giảm nhân tạo này vào tập dữ liệu cuối kỳ, tập kiểm thử 14 ngày ở các bước mô hình hóa sẽ bị sai lệch nghiêm trọng.

### Cập nhật `config.json`
Đã bổ sung tường minh 2 trường vào [config.json](../config.json) (không thay đổi các tham số nghiên cứu cố định khác):
- `"analysis_start_date": "2017-01-05"`
- `"analysis_end_date": "2018-08-21"`

---

## 2. Số lượng đơn hàng `delivered`

- Tổng số đơn hàng thô trong `olist_orders_dataset.csv`: **99,441**
- Số đơn `order_status == "delivered"` trên toàn bộ thời gian: **96,478** (**97.02%**)
- Số đơn bị loại do khác trạng thái: **2,963**
- Số đơn `delivered` thiếu dòng trong `order_items`: **0**
- Số đơn `delivered` nằm trong phạm vi nghiên cứu (`2017-01-05` đến `2018-08-21`): **95,530** (loại 948 đơn nằm ngoài phạm vi ngày đã chọn: 267 đơn năm 2016 + 681 đơn giai đoạn `2018-08-22`–`2018-08-29`).

---

## 3. Kết quả kiểm tra dữ liệu giá (`order_items.price`)

Trên toàn bộ **112,650** bản ghi của `olist_order_items_dataset.csv`:
- **Kiểu dữ liệu:** `float64` (numeric hợp lệ)
- **Giá trị thiếu (`NaN`):** `0`
- **Giá trị vô hạn (`inf`):** `0`
- **Giá trị âm (`< 0`):** `0`
- **Giá trị bằng 0 (`== 0`):** `0`
- **Phân bố giá trị (`BRL`):** `min = 0.85`, `1% = 9.99`, `5% = 17.00`, `25% = 39.90`, `50% (median) = 74.99`, `75% = 134.90`, `95% = 349.90`, `99% = 890.00`, `max = 6,735.00`; `mean = 120.65`, `std = 183.63`.

---

## 4. Kết quả join `orders` và `order_items`

Thực hiện `order_items.merge(orders_delivered_scoped[['order_id', 'purchase_date']], on='order_id', how='inner', validate='many_to_one')`:
- Số `order_id` `delivered` trong phạm vi trước join: **95,530**
- Số `order_id` `delivered` có item sau join: **95,530**
- Số dòng `order_items` khớp kỳ vọng / thực tế sau join: **109,100** / **109,100** (chênh lệch: `0` dòng)
- Tổng `price` trước tổng hợp / sau join: **13,105,072.33 BRL** / **13,105,072.33 BRL** (chênh lệch: `0.000000 BRL`)

---

## 5. Cách tính `daily_delivered_revenue`

- Chuẩn hóa `order_purchase_timestamp` (`0` giá trị lỗi `NaT` trên `99,441` dòng) sang `purchase_date` (`datetime64`).
- Gom nhóm các dòng đã join theo `purchase_date`:
  - `daily_delivered_revenue`: tổng `order_items.price` (`BRL`), làm tròn 2 chữ số thập phân khi lưu CSV.
  - `daily_order_count`: số `order_id` duy nhất theo ngày (cột chẩn đoán).
  - `daily_item_count`: số dòng `order_item_id` theo ngày (cột chẩn đoán).
- Không cộng `freight_value` và không sử dụng `payment_value`.

---

## 6. Cách xử lý ngày không có giao dịch

- Tạo trục lịch ngày liên tục (`freq="D"`) từ `2017-01-05` đến `2018-08-21` gồm **594** ngày và reindex chuỗi đã tổng hợp.
- Bên trong phạm vi hợp lệ `2017-01-05`–`2018-08-21`, số ngày không có đơn `delivered` là **0** ngày (cả 594/594 ngày đều có doanh thu dương).
- Các ngày bên ngoài phạm vi (`2016-09-04`–`2017-01-04` và giai đoạn right-censoring / cắt sổ `2018-08-22`–`2018-10-17`) **không** được đưa vào chuỗi và **không** bị điền `0`.

---

## 7. Thống kê mô tả chuỗi doanh thu (`daily_delivered_revenue.csv`)

- **File kết quả:** [daily_delivered_revenue.csv](../data/processed/daily_delivered_revenue.csv) (**594** dòng × **4** cột: `date`, `daily_delivered_revenue`, `daily_order_count`, `daily_item_count`)
- **Số ngày có doanh thu dương / bằng 0:** **594** (`100%`) / **0** (`0.00%`)
- **Tổng doanh thu hàng hóa toàn giai đoạn:** **13,105,072.33 BRL**
- **Trung bình (`mean`):** **22,062.41 BRL**
- **Độ lệch chuẩn (`std`):** **12,176.84 BRL**
- **Trung vị (`median`):** **20,493.47 BRL**
- **Nhỏ nhất (`min`):** **396.90 BRL** (`2017-01-05`)
- **Phân vị:** `p05 = 6,054.05`, `Q1 (25%) = 13,146.48`, `Q3 (75%) = 28,842.69`, `p95 = 41,112.25`, `p99 = 49,895.91` BRL
- **Lớn nhất (`max`):** **149,916.58 BRL** (`2017-11-24`)

---

## 8. Các điểm bất thường được phát hiện (IQR)

Áp dụng quy tắc IQR (`Q1 = 13,146.48`, `Q3 = 28,842.69`, `IQR = 15,696.22`, ngưỡng trên `Q3 + 1.5 × IQR = 52,387.01 BRL`), phát hiện **6 ngày** vượt ngưỡng trên (không có ngày nào dưới ngưỡng dưới `-10,397.85 BRL`):

| Ngày (`date`) | `daily_delivered_revenue` (BRL) | `daily_order_count` | `daily_item_count` | Nhận định |
| :--- | ---: | ---: | ---: | :--- |
| `2017-11-24` | 149,916.58 | 1,147 | 1,345 | Đỉnh Black Friday 2017 (hoạt động mua sắm thực tế) |
| `2017-11-25` | 59,928.51 | 487 | 569 | Ngày liền sau Black Friday 2017 |
| `2018-05-16` | 55,562.13 | 351 | 400 | Ngày cao điểm thực tế giữa tháng 05/2018 |
| `2018-08-06` | 53,475.41 | 363 | 421 | Đầu tuần cao điểm tháng 08/2018 |
| `2018-05-07` | 52,726.03 | 363 | 409 | Đầu tuần cao điểm tháng 05/2018 |
| `2018-05-14` | 52,633.10 | 355 | 404 | Đầu tuần cao điểm tháng 05/2018 |

Tất cả 6 điểm này đều đi kèm số đơn hàng (`351`–`1,147` đơn/ngày) tăng tương ứng, phản ánh nhu cầu thực tế chứ không phải lỗi nhập liệu, nên **được giữ nguyên hoàn toàn**.

---

## 9. Các giới hạn còn tồn tại

1. **Nhãn hồi cứu:** `daily_delivered_revenue` phản ánh giá trị hàng hóa của các đơn cuối cùng đã giao thành công quy gán về ngày đặt mua (`order_purchase_timestamp`), không phải doanh thu kế toán và không quan sát được trạng thái giao cuối cùng ngay tại thời điểm đặt hàng.
2. **Độ dài chuỗi (~19.5 tháng / 594 ngày):** Chỉ quan sát được trọn vẹn một mùa Black Friday (`2017-11`), nên cần cẩn trọng khi học tính thời vụ năm.
3. **Biến động quy mô tăng trưởng theo thời gian:** Giai đoạn đầu 2017 có mức doanh thu thấp hơn rõ rệt so với nửa cuối 2017 và năm 2018 (xu hướng tăng trưởng nền tảng), điều này sẽ được phân tích kỹ hơn ở Task 04 (EDA & Time Series Diagnostics).
