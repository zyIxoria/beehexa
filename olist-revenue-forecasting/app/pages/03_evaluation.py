"""Page 3 — Frozen Validation & Test Model Evaluation."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from app.components.charts import plot_horizon_mae, plot_val_vs_test_mae
from app.components.notices import render_synthetic_disclaimer
from app.config import REPORTS_ANALYSIS_DIR, REPORTS_EVAL_DIR, STATISTICAL_NOTE_VI
from app.services.data_service import load_analysis_artifacts, load_evaluation_artifacts
from app.utils.formatting import format_millions_vnd, format_pct


@st.cache_data(show_spinner=False)
def _cached_eval():
    return load_evaluation_artifacts(), load_analysis_artifacts()


def render() -> None:
    st.title("Đánh giá & So sánh Mô hình (Validation 2024 vs Test 2025)")
    st.markdown(
        "Hiển thị nguyên trạng toàn bộ chỉ số đã đóng băng từ **Task 06** (`results/model_evaluation/`) "
        "và bảng tổng hợp sai số có hướng **Task 07** (`test_error_metrics_by_model.csv`), không tính lại hay chỉnh sửa số liệu lịch sử."
    )

    eval_data, analysis_data = _cached_eval()
    val_sum = eval_data["validation_summary"]
    test_sum = eval_data["test_summary"]
    test_err = analysis_data["test_error_metrics_by_model"]
    test_by_h = eval_data["test_by_horizon"]

    st.info(STATISTICAL_NOTE_VI)

    merged_test = test_sum.merge(
        test_err[["model_name", "sMAPE", "ME"]],
        on="model_name",
        how="left",
    ).sort_values("MAE")

    tab_test, tab_val = st.tabs(["Kết quả Test Holdout (2025, 364 ngày)", "Kết quả Validation (2024, 364 ngày)"])
    with tab_test:
        test_disp = pd.DataFrame(
            {
                "Mô hình": merged_test["model_name"],
                "MAE (M VND)": merged_test["MAE"].map(format_millions_vnd),
                "RMSE (M VND)": merged_test["RMSE"].map(format_millions_vnd),
                "MAPE (%)": merged_test["MAPE"].map(format_pct),
                "sMAPE (%)": merged_test["sMAPE"].map(format_pct),
                "ME (M VND)": merged_test["ME"].map(format_millions_vnd),
                "Train Time (s)": merged_test["total_train_time_sec"].map(lambda x: f"{x:.2f}s"),
            }
        )
        st.dataframe(test_disp, width="stretch", hide_index=True)

    with tab_val:
        val_disp = pd.DataFrame(
            {
                "Mô hình": val_sum["model_name"],
                "MAE (M VND)": val_sum["MAE"].map(format_millions_vnd),
                "RMSE (M VND)": val_sum["RMSE"].map(format_millions_vnd),
                "MAPE (%)": val_sum["MAPE"].map(format_pct),
                "Fold Std MAE": val_sum["std_fold_MAE"].map(format_millions_vnd),
                "Train Time (s)": val_sum["total_train_time_sec"].map(lambda x: f"{x:.2f}s"),
            }
        )
        st.dataframe(val_disp, width="stretch", hide_index=True)

    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(plot_val_vs_test_mae(val_sum, test_sum), width="stretch")
    with c2:
        st.plotly_chart(plot_horizon_mae(test_by_h), width="stretch")

    with st.expander("Biểu đồ tổng hợp từ Task 06 & Task 07 (PNG gốc)", expanded=False):
        p1 = REPORTS_EVAL_DIR / "05_test_actual_vs_predicted_windows.png"
        p2 = REPORTS_ANALYSIS_DIR / "12_validation_vs_test_performance.png"
        if p1.exists():
            st.image(str(p1), caption="Thực tế vs Dự báo qua 26 Test Windows năm 2025 (Task 06)")
        if p2.exists():
            st.image(str(p2), caption="So sánh hiệu năng & thứ hạng Validation 2024 vs Test 2025 (Task 07)")

    render_synthetic_disclaimer()
