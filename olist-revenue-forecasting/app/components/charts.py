"""Interactive Plotly chart builders for the NovaCommerce V2 Streamlit application."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

MODEL_COLORS = {
    "XGBoost Regressor": "#d62728",
    "Ridge Regression": "#1f77b4",
    "Random Forest Regressor": "#2ca02c",
    "Seasonal Naive Forecast": "#7f8c8d",
    "Naive Forecast": "#95a5a6",
}


def plot_daily_revenue_series(daily_df: pd.DataFrame) -> go.Figure:
    """Plot 5-year daily delivered revenue series with 30-day rolling visual guide."""
    df = daily_df.sort_values("date").copy()
    df["roll_30_m"] = df["daily_delivered_revenue"].rolling(30, min_periods=1).mean() / 1e6
    df["rev_m"] = df["daily_delivered_revenue"] / 1e6

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=df["date"],
            y=df["rev_m"],
            mode="lines",
            name="Doanh thu ngày",
            line=dict(color="#5b8db8", width=1.1),
            opacity=0.65,
            hovertemplate="Ngày: %{x|%Y-%m-%d}<br>Doanh thu: %{y:,.2f}M VND<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=df["date"],
            y=df["roll_30_m"],
            mode="lines",
            name="Trung bình trượt 30 ngày",
            line=dict(color="#c0392b", width=2.2),
            hovertemplate="Ngày: %{x|%Y-%m-%d}<br>MA 30d: %{y:,.2f}M VND<extra></extra>",
        )
    )
    fig.update_layout(
        title="Chuỗi thời gian daily_delivered_revenue (2021-01-01 đến 2025-12-31)",
        xaxis_title="Ngày đặt hàng",
        yaxis_title="Doanh thu (Triệu VND)",
        hovermode="x unified",
        height=420,
        margin=dict(l=20, r=20, t=50, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def plot_monthly_and_annual_revenue(daily_df: pd.DataFrame) -> tuple[go.Figure, go.Figure]:
    """Build interactive monthly revenue line/bar chart and annual total/mean chart."""
    df = daily_df.copy()
    df["year"] = df["date"].dt.year.astype(str)
    df["year_month"] = df["date"].dt.to_period("M").astype(str)

    monthly = df.groupby("year_month", as_index=False).agg(
        total_m=("daily_delivered_revenue", lambda s: float(s.sum()) / 1e6),
        mean_m=("daily_delivered_revenue", lambda s: float(s.mean()) / 1e6),
    )
    fig_m = px.bar(
        monthly,
        x="year_month",
        y="total_m",
        title="Tổng doanh thu theo tháng (Triệu VND)",
        labels={"year_month": "Tháng", "total_m": "Tổng doanh thu (M VND)"},
    )
    fig_m.update_traces(marker_color="#2c6fad", hovertemplate="Tháng: %{x}<br>Tổng: %{y:,.2f}M VND<extra></extra>")
    fig_m.update_layout(height=360, margin=dict(l=20, r=20, t=45, b=20), xaxis_tickangle=-45)

    annual = df.groupby("year", as_index=False).agg(
        total_m=("daily_delivered_revenue", lambda s: float(s.sum()) / 1e6),
        mean_m=("daily_delivered_revenue", lambda s: float(s.mean()) / 1e6),
    )
    fig_y = px.bar(
        annual,
        x="year",
        y="total_m",
        text=annual["mean_m"].map(lambda v: f"TB {v:,.2f}M/ngày"),
        title="Tổng doanh thu theo năm 2021–2025 (Triệu VND)",
        labels={"year": "Năm", "total_m": "Tổng doanh thu (M VND)"},
    )
    fig_y.update_traces(
        marker_color="#1f4e79",
        textposition="outside",
        hovertemplate="Năm: %{x}<br>Tổng: %{y:,.2f}M VND<extra></extra>",
    )
    fig_y.update_layout(height=360, margin=dict(l=20, r=20, t=45, b=20), yaxis=dict(range=[0, annual["total_m"].max() * 1.18]))
    return fig_m, fig_y


def plot_history_and_forecast(
    daily_df: pd.DataFrame,
    forecast_dfs: dict[str, pd.DataFrame],
    forecast_origin: str,
    history_days: int = 90,
) -> go.Figure:
    """Plot recent actual history up to forecast_origin followed by 14-day model forecast(s)."""
    origin_dt = pd.Timestamp(forecast_origin).normalize()
    hist = daily_df[daily_df["date"] <= origin_dt].sort_values("date").tail(history_days).copy()

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=hist["date"],
            y=hist["daily_delivered_revenue"] / 1e6,
            mode="lines+markers",
            name=f"Lịch sử thực tế ({history_days} ngày gần nhất)",
            line=dict(color="#1f2937", width=2.2),
            marker=dict(size=4),
            hovertemplate="Ngày: %{x|%Y-%m-%d}<br>Thực tế: %{y:,.2f}M VND<extra></extra>",
        )
    )

    last_hist_date = hist["date"].iloc[-1]
    last_hist_val = float(hist["daily_delivered_revenue"].iloc[-1]) / 1e6

    for model_name, fdf in forecast_dfs.items():
        f_dates = [last_hist_date] + pd.to_datetime(fdf["forecast_date"]).tolist()
        f_vals = [last_hist_val] + (fdf["predicted_revenue_vnd"].astype(float) / 1e6).tolist()
        color = MODEL_COLORS.get(model_name, "#d62728")
        fig.add_trace(
            go.Scatter(
                x=f_dates,
                y=f_vals,
                mode="lines+markers",
                name=f"Dự báo 14 ngày ({model_name})",
                line=dict(color=color, width=2.5, dash="solid" if len(forecast_dfs) == 1 else "dash"),
                marker=dict(size=6),
                hovertemplate=f"{model_name}<br>Ngày: %{{x|%Y-%m-%d}}<br>Dự báo: %{{y:,.2f}}M VND<extra></extra>",
            )
        )

    fig.add_vline(x=origin_dt.timestamp() * 1000, line_width=1.5, line_dash="dot", line_color="#6b7280")
    fig.update_layout(
        title=f"Lịch sử Thực tế và Dự báo 14 ngày tiếp theo (Origin: {forecast_origin})",
        xaxis_title="Ngày",
        yaxis_title="Doanh thu (Triệu VND)",
        hovermode="x unified",
        height=440,
        margin=dict(l=20, r=20, t=55, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def plot_val_vs_test_mae(val_sum: pd.DataFrame, test_sum: pd.DataFrame) -> go.Figure:
    """Plot Validation vs Test MAE side-by-side from frozen evaluation tables."""
    v = val_sum[["model_name", "MAE"]].assign(Split="Validation (2024, 364 ngày)")
    t = test_sum[["model_name", "MAE"]].assign(Split="Test Holdout (2025, 364 ngày)")
    merged = pd.concat([v, t], ignore_index=True)
    merged["MAE_M"] = merged["MAE"] / 1e6
    order = test_sum.sort_values("MAE")["model_name"].tolist()

    fig = px.bar(
        merged,
        x="model_name",
        y="MAE_M",
        color="Split",
        barmode="group",
        category_orders={"model_name": order},
        color_discrete_map={
            "Validation (2024, 364 ngày)": "#4c72b0",
            "Test Holdout (2025, 364 ngày)": "#c44e52",
        },
        title="So sánh MAE (Triệu VND) giữa Validation 2024 và Test 2025",
        labels={"model_name": "Mô hình", "MAE_M": "MAE (Triệu VND)"},
    )
    fig.update_traces(hovertemplate="%{x}<br>%{fullData.name}: %{y:,.2f}M VND<extra></extra>")
    fig.update_layout(height=400, margin=dict(l=20, r=20, t=50, b=20))
    return fig


def plot_horizon_mae(test_by_horizon: pd.DataFrame) -> go.Figure:
    """Plot Test MAE by forecast horizon h=1..14 across all 5 models."""
    df = test_by_horizon.copy()
    df["MAE_M"] = df["MAE"] / 1e6
    fig = px.line(
        df,
        x="horizon",
        y="MAE_M",
        color="model_name",
        markers=True,
        color_discrete_map=MODEL_COLORS,
        title="Diễn biến Test MAE theo chân trời dự báo h = 1..14",
        labels={"horizon": "Forecast Horizon (ngày)", "MAE_M": "MAE (Triệu VND)", "model_name": "Mô hình"},
    )
    fig.update_xaxes(dtick=1)
    fig.update_layout(height=400, hovermode="x unified", margin=dict(l=20, r=20, t=50, b=20))
    return fig
