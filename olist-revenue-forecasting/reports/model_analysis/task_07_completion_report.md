# Báo cáo Hoàn thành Phân tích & Kết luận (Task 07) — NovaCommerce V2

**Dự án:** Nghiên cứu và ứng dụng các mô hình học máy trong dự báo doanh thu thương mại điện tử  
**Dữ liệu:** NovaCommerce V2 (`2021-01-01` đến `2025-12-31`, `1,826` ngày)  
**Trạng thái:** Đã hoàn tất phân tích lỗi, giải thích mô hình, phân tích tổng quát hóa, chuẩn hóa các mục W1–W4 sau kiểm toán độc lập và hoàn thiện bộ báo cáo V2.

## Artifacts đã xác minh trên NovaCommerce V2
- **Code & Tests:** [src/evaluation/error_analysis.py](file:///D:/Filehoc/beehexa/olist-revenue-forecasting/src/evaluation/error_analysis.py), [tests/test_model_analysis.py](file:///D:/Filehoc/beehexa/olist-revenue-forecasting/tests/test_model_analysis.py).
- **Notebook:** [notebooks/07_error_analysis_model_interpretation.ipynb](file:///D:/Filehoc/beehexa/olist-revenue-forecasting/notebooks/07_error_analysis_model_interpretation.ipynb).
- **10 bảng CSV (`results/model_analysis/`):** `test_error_metrics_by_model.csv`, `test_error_by_window.csv`, `test_error_by_weekday.csv`, `test_error_by_promo_status.csv`, `test_error_by_horizon.csv`, `ridge_coefficients_by_horizon.csv`, `random_forest_feature_importance.csv`, `xgboost_feature_importance.csv`, `baseline_improvement.csv`, `window_stability_summary.csv`.
- **12 biểu đồ PNG (`reports/model_analysis/`, 150 DPI):** `01`..`12`, trong đó biểu đồ 5 mang tên chuẩn hóa [05_actual_vs_predicted_2025_detail.png](file:///D:/Filehoc/beehexa/olist-revenue-forecasting/reports/model_analysis/05_actual_vs_predicted_2025_detail.png).
- **5 báo cáo Markdown (`reports/model_analysis/`):** [error_analysis_report.md](file:///D:/Filehoc/beehexa/olist-revenue-forecasting/reports/model_analysis/error_analysis_report.md), [model_interpretation_report.md](file:///D:/Filehoc/beehexa/olist-revenue-forecasting/reports/model_analysis/model_interpretation_report.md), [model_generalization_analysis.md](file:///D:/Filehoc/beehexa/olist-revenue-forecasting/reports/model_analysis/model_generalization_analysis.md), [final_research_conclusion.md](file:///D:/Filehoc/beehexa/olist-revenue-forecasting/reports/model_analysis/final_research_conclusion.md), [task_07_completion_report.md](file:///D:/Filehoc/beehexa/olist-revenue-forecasting/reports/model_analysis/task_07_completion_report.md).
