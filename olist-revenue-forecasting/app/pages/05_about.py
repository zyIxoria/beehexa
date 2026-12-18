"""Page 5 — About & Methodology."""

from __future__ import annotations

import streamlit as st

from app.components.notices import render_retrospective_warning, render_synthetic_disclaimer
from app.config import APP_UPDATED_DATE, APP_VERSION


def render() -> None:
    st.title("Giới thiệu & Phương pháp Nghiên cứu")
    st.markdown(f"**Phiên bản ứng dụng:** `{APP_VERSION}` | **Cập nhật:** `{APP_UPDATED_DATE}`")

    render_synthetic_disclaimer()
    render_retrospective_warning()

    st.subheader("1. Đề tài & Mục tiêu Nghiên cứu")
    st.markdown(
        '- **Tên đề tài:** *"Nghiên cứu và ứng dụng các mô hình học máy trong dự báo doanh thu thương mại điện tử."*\n'
        "- **Bài toán:** Dự báo chuỗi thời gian doanh thu theo ngày (`Daily`, `horizon = 14` ngày liên tiếp) bằng chiến lược "
        "**Direct Multi-Output Forecasting** — tại gốc dự báo $t$, mô hình sử dụng `47` đặc trưng lịch sử và lịch tất định để dự báo đồng thời $y_{t+1} \\dots y_{t+14}$."
    )

    st.subheader("2. Mô tả Dữ liệu NovaCommerce V2 & Biến Mục tiêu")
    st.markdown(
        "- **Phạm vi:** `2021-01-01` đến `2025-12-31` (`1,826` ngày liên tục), `120` SKU (`6` ngành hàng), `349,574` đơn hàng, `566,239` dòng sản phẩm, tái lập bằng `random_seed = 42`.\n"
        "- **Định nghĩa target (`daily_delivered_revenue`):** Tổng `quantity * unit_price - discount_amount` (đơn vị `VND`, không tính phí ship) cho các đơn thỏa đồng thời `order_status == 'delivered'` và `payment_status == 'paid'`, tổng hợp hồi cứu theo `order_date`.\n"
        "- **Kiểm soát rò rỉ:** Biến `is_promo_period` **không** nằm trong `47` đặc trưng đầu vào; toàn bộ đặc trưng trượt/trễ kết thúc tại $\\le t$ và dữ liệu huấn luyện bị **purge 14 ngày** trước mọi gốc đánh giá."
    )

    st.subheader("3. Các Mô hình & Quy trình Temporal Validation")
    st.markdown(
        "- **5 phương pháp đối chiếu:** `Naive Forecast`, `Seasonal Naive Forecast`, `Ridge Regression` (`Pipeline(StandardScaler, Ridge)`), `Random Forest Regressor`, `XGBoost Regressor` (`MultiOutputRegressor` 14 estimators).\n"
        "- **Validation (`26` Expanding Folds × `14` ngày):** `2024-01-04` → `2025-01-01` (`364` ngày trọn năm 2024) dùng để chọn siêu tham số theo `MAE`.\n"
        "- **Test Holdout (`26` Rolling-Origin Windows × `14` ngày):** `2025-01-02` → `2025-12-31` (`364` ngày trọn năm 2025) dùng đánh giá độc lập cuối cùng.\n"
        "- **Kiểm định thống kê:** Áp dụng `Window Wilcoxon` ($n=26$), `Moving-Block Bootstrap 95% CI`, `Window-Cluster Bootstrap 95% CI` và hiệu chỉnh đa kiểm định `Holm-Bonferroni` theo từng họ giả thuyết."
    )

    st.subheader("4. Giới hạn Nghiên cứu Công khai")
    st.markdown(
        "1. **Dữ liệu mô phỏng:** Toàn bộ kết quả phản ánh bộ dữ liệu NovaCommerce V2 sinh bằng Python (`random_seed = 42`), không phải dữ liệu giao dịch thực tế hay dữ liệu nội bộ Beehexa.\n"
        "2. **Chỉ tiêu hồi cứu:** Không phải doanh thu kế toán ghi nhận tức thời tại thời điểm đặt đơn.\n"
        "3. **Thiếu lịch khuyến mãi & âm lịch định trước:** Các đợt sale lớn không báo trước (11.11, Black Friday) và dịch chuyển Tết Nguyên Đán là nguyên nhân chính gây sai số cực đại.\n"
        "4. **Ranh giới thống kê `XGBoost` vs `Ridge`:** Dù `XGBoost` đạt MAE điểm thấp nhất trên Test (`68.33M` vs `71.65M`), kiểm định sau Holm-Bonferroni (`p_holm = 0.1187`) chưa đủ bằng chứng khẳng định `XGBoost` vượt trội thống kê tuyệt đối trước `Ridge`."
    )
