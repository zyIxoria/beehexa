"""Page 2 — 14-Day Revenue Forecasting & CSV Export."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from app.components.charts import plot_history_and_forecast
from app.components.notices import render_retrospective_warning, render_synthetic_disclaimer
from app.config import DEFAULT_FORECAST_ORIGIN
from app.services.data_service import load_daily_revenue
from app.services.inference_service import (
    ModelArtifactNotFoundError,
    build_export_csv_bytes,
    generate_14_day_forecast,
    get_valid_production_origins,
    load_production_artifacts,
)
from app.utils.formatting import format_millions_vnd, format_vnd
from src.models.package_production_models import DEPLOYABLE_MODELS


@st.cache_resource(show_spinner=False)
def _cached_artifacts():
    return load_production_artifacts()


@st.cache_data(show_spinner=False)
def _cached_daily():
    return load_daily_revenue()


def render() -> None:
    st.title("Dự báo Doanh thu 14 Ngày Tiếp theo")
    st.markdown(
        "Thực hiện dự báo trực tiếp (**Direct Multi-Output Forecasting**) cho **`14` ngày liên tiếp** (`h = 1..14`) "
        "từ các mô hình đã đóng gói với đúng bộ `47` đặc trưng và quy tắc tiền xử lý của nghiên cứu."
    )
    render_retrospective_warning()

    try:
        artifacts = _cached_artifacts()
    except ModelArtifactNotFoundError as exc:
        st.error(f"Không thể nạp model artifact phục vụ dự báo: {exc}")
        st.code(r".\.venv\Scripts\python.exe -m src.models.package_production_models", language="powershell")
        return
    except Exception as exc:  # pragma: no cover - defensive guard
        st.error(f"Lỗi khi kiểm tra tính nhất quán của artifact/metadata: {exc}")
        return

    daily_df = _cached_daily()
    manifest = artifacts["manifest"]
    valid_origins = get_valid_production_origins(daily_df, manifest)
    default_origin = DEFAULT_FORECAST_ORIGIN if DEFAULT_FORECAST_ORIGIN in valid_origins else valid_origins[-1]
    default_model = manifest.get("default_model", "XGBoost Regressor")
    model_options = list(DEPLOYABLE_MODELS)
    default_model_idx = model_options.index(default_model) if default_model in model_options else 0

    with st.container(border=True):
        col1, col2, col3 = st.columns([1.2, 1.4, 1.1])
        with col1:
            selected_origin = st.selectbox(
                "Forecast Origin (Gốc dự báo)",
                options=valid_origins,
                index=valid_origins.index(default_origin),
                help="Chỉ cho phép các gốc hậu huấn luyện (sau 2025-12-17) để tránh chồng lấn nhãn tương lai; mặc định 2025-12-31 cho dự báo 2026-01-01..2026-01-14.",
            )
        with col2:
            selected_model = st.selectbox(
                "Mô hình dự báo (mặc định chọn từ Validation #1)",
                options=model_options,
                index=default_model_idx,
            )
        with col3:
            compare_all = st.checkbox("So sánh thêm 3 mô hình ML trên đồ thị", value=False)
            history_days = st.slider("Số ngày lịch sử hiển thị", min_value=30, max_value=180, value=90, step=15)

        run_clicked = st.button("Thực hiện dự báo 14 ngày", type="primary", width="stretch")

    state_key = "task09_last_forecast"
    if run_clicked or state_key not in st.session_state:
        with st.spinner("Đang tạo 47 đặc trưng lịch sử và tính toán dự báo 14 ngày..."):
            try:
                forecast_df, summary = generate_14_day_forecast(
                    daily_df=daily_df,
                    forecast_origin=selected_origin,
                    model_name=selected_model,
                    artifacts=artifacts,
                )
                compare_dfs = {selected_model: forecast_df}
                if compare_all:
                    for m_other in model_options:
                        if m_other != selected_model:
                            other_df, _ = generate_14_day_forecast(
                                daily_df=daily_df,
                                forecast_origin=selected_origin,
                                model_name=m_other,
                                artifacts=artifacts,
                            )
                            compare_dfs[m_other] = other_df
                st.session_state[state_key] = {
                    "forecast_df": forecast_df,
                    "summary": summary,
                    "compare_dfs": compare_dfs,
                }
            except Exception as exc:
                st.error(f"Không thể tạo dự báo cho origin '{selected_origin}': {exc}")
                return

    res = st.session_state[state_key]
    forecast_df = res["forecast_df"]
    summary = res["summary"]
    compare_dfs = res["compare_dfs"]

    # Re-run cleanly if user toggled compare_all or changed controls after initial load without clicking button
    if (
        summary["forecast_origin"] != selected_origin
        or summary["model_name"] != selected_model
        or (compare_all and len(compare_dfs) == 1)
        or (not compare_all and len(compare_dfs) > 1)
    ):
        st.info("Thông số lựa chọn đã thay đổi — nhấn **Thực hiện dự báo 14 ngày** để cập nhật kết quả mới.")

    st.caption(
        f"**Forecast origin:** `{summary['forecast_origin']}` | "
        f"**Khoảng dự báo:** `{summary['forecast_start']}` → `{summary['forecast_end']}` | "
        f"**Mô hình:** `{summary['model_name']}` | "
        f"**Phiên bản:** `{summary['model_version']}`"
    )

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Tổng dự báo 14 ngày", format_millions_vnd(summary["total_14d_vnd"]), format_vnd(summary["total_14d_vnd"]))
    k2.metric("Trung bình mỗi ngày", format_millions_vnd(summary["mean_daily_vnd"]), format_vnd(summary["mean_daily_vnd"]))
    k3.metric("Ngày dự báo cao nhất", format_millions_vnd(summary["max_day_vnd"]), summary["max_day_date"])
    k4.metric("Ngày dự báo thấp nhất", format_millions_vnd(summary["min_day_vnd"]), summary["min_day_date"])

    st.plotly_chart(
        plot_history_and_forecast(
            daily_df=daily_df,
            forecast_dfs=compare_dfs,
            forecast_origin=summary["forecast_origin"],
            history_days=history_days,
        ),
        width="stretch",
    )
    st.caption(
        "Lưu ý: Mô hình hiện tại xuất **dự báo điểm (point forecast)**; không hiển thị khoảng tin cậy giả định "
        "do chưa tích hợp mô hình ước lượng khoảng dự báo (Conformal / Quantile) vào pipeline nghiên cứu."
    )

    display_df = pd.DataFrame(
        {
            "Forecast Date": forecast_df["forecast_date"],
            "Horizon": forecast_df["horizon"],
            "Predicted Revenue (VND)": forecast_df["predicted_revenue_vnd"].map(lambda v: f"{v:,.0f}"),
            "Predicted Revenue (M VND)": forecast_df["predicted_revenue_vnd"].map(lambda v: f"{v / 1e6:,.2f}M"),
        }
    )
    st.subheader("Bảng dự báo 14 ngày chi tiết")
    st.dataframe(display_df, width="stretch", hide_index=True)

    csv_bytes = build_export_csv_bytes(forecast_df)
    st.download_button(
        label="Tải xuống kết quả dự báo (CSV)",
        data=csv_bytes,
        file_name=f"forecast_{summary['forecast_origin']}_{summary['model_name'].lower().replace(' ', '_')}.csv",
        mime="text/csv",
    )

    render_synthetic_disclaimer()
