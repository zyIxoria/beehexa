"""Central configuration and immutable domain constants for the Task 09 Streamlit app."""

from __future__ import annotations

from pathlib import Path

APP_TITLE = "NovaCommerce V2 — Revenue Forecasting Dashboard"
APP_VERSION = "1.0.0"
APP_UPDATED_DATE = "2026-12-18"

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "config.json"

DATA_RAW_DIR = PROJECT_ROOT / "data" / "synthetic" / "raw"
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "synthetic" / "processed"
DATA_FEATURES_DIR = PROJECT_ROOT / "data" / "synthetic" / "features"

DAILY_REVENUE_PATH = DATA_PROCESSED_DIR / "daily_delivered_revenue.csv"
FEATURE_METADATA_PATH = DATA_FEATURES_DIR / "feature_metadata.json"

EVAL_RESULTS_DIR = PROJECT_ROOT / "results" / "model_evaluation"
ANALYSIS_RESULTS_DIR = PROJECT_ROOT / "results" / "model_analysis"

REPORTS_EVAL_DIR = PROJECT_ROOT / "reports" / "model_evaluation"
REPORTS_ANALYSIS_DIR = PROJECT_ROOT / "reports" / "model_analysis"

MODELS_PRODUCTION_DIR = PROJECT_ROOT / "models" / "production"
PRODUCTION_MANIFEST_PATH = MODELS_PRODUCTION_DIR / "production_manifest.json"

TARGET_NAME = "daily_delivered_revenue"
CURRENCY = "VND"
FORECAST_HORIZON = 14
DEFAULT_FORECAST_ORIGIN = "2025-12-31"

RETROSPECTIVE_NOTICE_VI = (
    "**Lưu ý nghiệp vụ về biến mục tiêu (`daily_delivered_revenue`):** "
    "`daily_delivered_revenue` là tổng giá trị hàng hóa (`quantity * unit_price - discount_amount`, "
    "không gồm phí vận chuyển) của các đơn hàng đạt đồng thời `order_status == 'delivered'` và "
    "`payment_status == 'paid'`, được tổng hợp **hồi cứu theo ngày đặt hàng (`order_date`)**. "
    "Dự báo phản ánh chỉ tiêu nghiên cứu hồi cứu này, **không** phải doanh thu kế toán và trạng thái "
    "giao hàng/thanh toán thực tế chỉ được xác nhận sau thời điểm đặt đơn."
)

SYNTHETIC_DISCLOSURE_VI = (
    "**Tuyên bố nguồn dữ liệu:** Toàn bộ dữ liệu thuộc bộ **NovaCommerce V2 (Synthetic Dataset)** "
    "được mô phỏng bằng Python (`random_seed = 42`) với sự hỗ trợ của AI cho mục đích nghiên cứu học máy; "
    "**không** phải dữ liệu giao dịch thực tế hay dữ liệu nội bộ của công ty Beehexa."
)

STATISTICAL_NOTE_VI = (
    "Trên tập Test 2025 (`364` ngày / `26` cửa sổ), **XGBoost Regressor** đạt MAE điểm thấp nhất "
    "(`68.33M VND`), bám sát bởi **Ridge Regression** (`71.65M VND`) và **Random Forest Regressor** (`72.39M VND`). "
    "Tuy nhiên, kiểm định cấp khối sau hiệu chỉnh Holm-Bonferroni (`Window Wilcoxon p_holm = 0.1187`) "
    "**chưa đủ bằng chứng thống kê** để khẳng định XGBoost vượt trội tuyệt đối so với Ridge."
)
