"""Page 1 — Overview Dashboard."""

from __future__ import annotations

import streamlit as st

from app.components.charts import plot_daily_revenue_series, plot_monthly_and_annual_revenue
from app.components.notices import render_retrospective_warning, render_synthetic_disclaimer
from app.services.data_service import load_daily_revenue, load_dataset_overview_stats
from app.utils.formatting import format_millions_vnd, format_vnd


@st.cache_data(show_spinner=False)
def _cached_overview():
    return load_dataset_overview_stats(), load_daily_revenue()


def render() -> None:
    st.title("Tổng quan Dữ liệu NovaCommerce V2")
    st.markdown(
        "Trang tổng quan trình bày quy mô bộ dữ liệu thương mại điện tử mô phỏng **NovaCommerce V2** "
        "và chuỗi biến mục tiêu **`daily_delivered_revenue`** trong giai đoạn 5 năm (`2021-01-01` đến `2025-12-31`)."
    )
    render_retrospective_warning()

    stats, daily_df = _cached_overview()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Tổng target (5 năm, VND)", f"{stats['total_revenue_vnd'] / 1e6:,.2f}M", format_vnd(stats["total_revenue_vnd"]))
    c2.metric("Tổng số đơn hàng (Orders)", f"{stats['total_orders']:,}", f"Hợp lệ delivered+paid: {stats['delivered_paid_orders']:,}")
    c3.metric("Tổng dòng sản phẩm (Items)", f"{stats['total_order_items']:,}", f"{stats['n_skus']} SKU / {stats['n_categories']} ngành hàng")
    c4.metric("Khoảng thời gian", f"{stats['n_days']:,} ngày", f"{stats['date_start']} → {stats['date_end']}")

    c5, c6, c7 = st.columns(3)
    c5.metric("Doanh thu TB / ngày", format_millions_vnd(stats["mean_daily_revenue_vnd"]))
    c6.metric("Trung vị / ngày", format_millions_vnd(stats["median_daily_revenue_vnd"]))
    c7.metric("Số ngày doanh thu = 0", f"{stats['zero_revenue_days']} ngày")

    st.plotly_chart(plot_daily_revenue_series(daily_df), width="stretch")

    fig_monthly, fig_annual = plot_monthly_and_annual_revenue(daily_df)
    col_left, col_right = st.columns([1.35, 1.0])
    with col_left:
        st.plotly_chart(fig_monthly, width="stretch")
    with col_right:
        st.plotly_chart(fig_annual, width="stretch")

    with st.expander("Tóm tắt định nghĩa dữ liệu & target", expanded=False):
        st.markdown(
            "- **Tần suất chuỗi:** Hằng ngày (`D`), không có ngày thiếu hoặc ngày trùng (`1,826` ngày liên tục).\n"
            "- **Công thức target:** `SUM(quantity * unit_price - discount_amount)` chỉ cho các đơn thỏa đồng thời "
            "`order_status == 'delivered'` và `payment_status == 'paid'`, gán theo `order_date`, không tính phí vận chuyển.\n"
            "- **Động học 5 năm:** Mở rộng nhanh (2021) → suy giảm lưu lượng đơn (2022) → phục hồi (2023) → tăng trưởng (2024) → trưởng thành/bão hòa nhẹ cuối năm (2025)."
        )

    render_synthetic_disclaimer()
