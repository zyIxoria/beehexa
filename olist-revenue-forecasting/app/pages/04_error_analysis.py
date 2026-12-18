"""Page 4 — Error Analysis, Permutation Importance & Residual Diagnostics (Task 07-08)."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from app.components.notices import render_synthetic_disclaimer
from app.config import REPORTS_ANALYSIS_DIR, REPORTS_EVAL_DIR
from app.services.data_service import load_analysis_artifacts
from app.utils.formatting import format_millions_vnd, format_pct


@st.cache_data(show_spinner=False)
def _cached_analysis():
    return load_analysis_artifacts()


def render() -> None:
    st.title("Phân tích Sai số, Giải thích Mô hình & Chẩn đoán Phần dư")
    st.markdown(
        "Tổng hợp nguyên trạng các kết quả từ **Task 07** và **Task 08** trên `results/model_analysis/` và `reports/model_analysis/`."
    )

    data = _cached_analysis()
    t1, t2, t3, t4 = st.tabs(
        [
            "Window & Horizon",
            "Thứ, Promo & Residual Bias",
            "Permutation Feature Importance",
            "Residual Diagnostics & Thống kê",
        ]
    )

    with t1:
        st.subheader("Sai số theo 26 Rolling Windows & 14 Forecast Horizons (Test 2025)")
        for fname, cap in [
            ("01_test_error_by_window.png", "Test MAE theo 26 cửa sổ 14 ngày năm 2025"),
            ("04_test_mae_by_horizon.png", "Diễn biến Test MAE theo horizon h=1..14"),
            ("05_actual_vs_predicted_2025_detail.png", "Chuỗi Thực tế vs Dự báo trọn năm 2025"),
        ]:
            p = REPORTS_ANALYSIS_DIR / fname
            if p.exists():
                st.image(str(p), caption=cap)

        with st.expander("Bảng dữ liệu theo Horizon (`test_error_by_horizon.csv`)", expanded=False):
            h_df = data["test_error_by_horizon"].copy()
            h_disp = pd.DataFrame(
                {
                    "Horizon": h_df["horizon"],
                    "Mô hình": h_df["model_name"],
                    "MAE (M VND)": h_df["MAE"].map(format_millions_vnd),
                    "RMSE (M VND)": h_df["RMSE"].map(format_millions_vnd),
                    "MAPE (%)": h_df["MAPE"].map(format_pct),
                    "ME (M VND)": h_df["ME"].map(format_millions_vnd),
                }
            )
            st.dataframe(h_disp, width="stretch", hide_index=True)

    with t2:
        st.subheader("Phân tích theo Thứ trong tuần, Trạng thái Khuyến mãi & Thiên hướng Sai số")
        promo = data["test_error_by_promo_status"].copy()
        promo_disp = pd.DataFrame(
            {
                "Nhóm ngày": promo["promo_label"],
                "Mô hình": promo["model_name"],
                "Số ngày": promo["n_predictions"],
                "Actual Mean": promo["actual_mean"].map(format_millions_vnd),
                "MAE": promo["MAE"].map(format_millions_vnd),
                "MAPE": promo["MAPE"].map(format_pct),
                "ME": promo["ME"].map(format_millions_vnd),
                "Underpredict Rate": promo["Underpredict_Rate_Pct"].map(format_pct),
            }
        )
        st.dataframe(promo_disp, width="stretch", hide_index=True)

        c1, c2 = st.columns(2)
        with c1:
            for fname, cap in [
                ("02_test_error_by_weekday.png", "Sai số theo thứ trong tuần"),
                ("06_underprediction_overprediction.png", "Tỷ lệ & độ lớn dự báo thiếu / thừa"),
            ]:
                p = REPORTS_ANALYSIS_DIR / fname
                if p.exists():
                    st.image(str(p), caption=cap)
        with c2:
            p3 = REPORTS_ANALYSIS_DIR / "03_promo_vs_nonpromo_error.png"
            p6 = REPORTS_EVAL_DIR / "06_test_error_distribution.png"
            if p3.exists():
                st.image(str(p3), caption="Chênh lệch sai số giữa Non-Promo (333d) và Promo (31d)")
            if p6.exists():
                st.image(str(p6), caption="Phân phối phần dư Test 2025 (Task 06)")

    with t3:
        st.subheader("Permutation Feature Importance Thống nhất (Validation 2024, 3 họ ML)")
        st.caption(
            "Phương án A (Mô hình cố định tiền Validation `origin <= 2023-12-20`, `n_repeats=15`, không chạm Test 2025): "
            "phản ánh độ nhạy đơn biến của từng mô hình cố định, không phải quan hệ nhân quả hay độ ổn định 26 folds."
        )
        p13 = REPORTS_ANALYSIS_DIR / "13_permutation_importance_all_models.png"
        if p13.exists():
            st.image(str(p13), caption="So sánh Top 15 Permutation Importance trên cùng thang đo MAE Increase (Task 08)")

        perm_df = data["permutation_importance_comparison"]
        top_perm = perm_df[perm_df["rank"] <= 10].sort_values(["model", "rank"])
        perm_disp = pd.DataFrame(
            {
                "Mô hình": top_perm["model"],
                "Hạng": top_perm["rank"],
                "Đặc trưng": top_perm["feature"],
                "Nhóm": top_perm["feature_group"],
                "MAE Increase": top_perm["val_perm_importance_mae"].map(format_millions_vnd),
                "Std": top_perm["val_perm_importance_std"].map(format_millions_vnd),
            }
        )
        st.dataframe(perm_disp, width="stretch", hide_index=True)

        p10 = REPORTS_ANALYSIS_DIR / "10_feature_importance_comparison.png"
        if p10.exists():
            st.image(str(p10), caption="Tỷ trọng đóng góp theo 5 nhóm đặc trưng từ chỉ số nội tại (Ridge |coef|, RF impurity, XGB gain)")

    with t4:
        st.subheader("Residual Diagnostics (XGBoost vs Ridge) & Kiểm định Holm-Bonferroni")
        p14 = REPORTS_ANALYSIS_DIR / "14_residual_diagnostics_test.png"
        if p14.exists():
            st.image(str(p14), caption="Residual vs Predicted, Phân phối phần dư (n=364) và ACF tại h=1 (26 origins cách đều 14 ngày)")

        bi = data["baseline_improvement"].copy()
        bi_disp = pd.DataFrame(
            {
                "Họ kiểm định": bi["holm_family"],
                "Mô hình": bi["model_name"],
                "Đối chiếu": bi["baseline_name"],
                "MAE Diff": bi["MAE_diff_VND"].map(format_millions_vnd),
                "Cải thiện": bi["MAE_improvement_pct"].map(format_pct),
                "Thắng Window": bi.apply(lambda r: f"{int(r['unit_wins'])}/{int(r['unit_total'])}", axis=1),
                "Window Wilcoxon p": bi["unit_wilcoxon_p"].map(lambda x: f"{x:.4g}"),
                "Holm p": bi["unit_wilcoxon_p_holm"].map(lambda x: f"{x:.4g}"),
            }
        )
        st.dataframe(bi_disp, width="stretch", hide_index=True)

    render_synthetic_disclaimer()
