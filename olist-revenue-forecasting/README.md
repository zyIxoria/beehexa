# Olist Revenue Forecasting Using Machine Learning

## 1. Project Description

This project implements a reproducible daily e-commerce revenue forecasting research pipeline on the **Olist Brazilian E-Commerce Public Dataset** using classical time-series baselines and supervised machine learning models.

- **Research Topic:** *"Nghiên cứu và ứng dụng các mô hình học máy trong dự báo doanh thu thương mại điện tử."*
- **Problem Type:** Time Series Forecasting, Supervised Learning, Regression (tabular data)
- **Forecast Frequency:** Daily (`D`)
- **Forecast Horizon:** 14 consecutive days
- **Currency:** Brazilian Real (`BRL`)
- **Main Analysis Period:** `2017-01-05` to `2018-08-21` (`594` continuous days; `2017-01-05` to `2018-08-29` retained only for sensitivity analysis)

> **Data & Affiliation Notice:** The Olist Brazilian E-Commerce dataset is **public research data** from Kaggle and is **not** Beehexa internal company data. This project is an independent research study separate from Beehexa internal operations.

---

## 2. Research Objective

The objective of this research is to formulate, profile, clean, diagnose, engineer features for, and rigorously evaluate 14-day daily e-commerce merchandise revenue forecasts under chronological validation. Specifically, the study will compare:

1. **Naive Forecast** (baseline)
2. **Seasonal Naive Forecast** (weekly cycle baseline)
3. **Ridge Regression** (regularized linear model)
4. **Random Forest Regressor** (bagging tree ensemble)
5. **XGBoost Regressor** (gradient boosting tree ensemble)

Planned evaluation metrics: **MAE**, **RMSE**, and **sMAPE**.

---

## 3. Dataset Source and License

- **Dataset:** Brazilian E-Commerce Public Dataset by Olist
- **Official Source:** [Kaggle — Olist Brazilian E-Commerce](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce)
- **License:** **CC BY-NC-SA 4.0** (Attribution-NonCommercial-ShareAlike 4.0 International). Usage must comply with attribution, non-commercial, and share-alike terms.
- **Repository Policy:** Raw and processed CSV datasets are excluded via `.gitignore` and must not be committed to the public repository.

Raw CSV files downloaded into `data/raw/` (Task 02):
- `olist_orders_dataset.csv` (`99,441` rows × `8` columns)
- `olist_order_items_dataset.csv` (`112,650` rows × `7` columns)
- `olist_products_dataset.csv` (`32,951` rows × `9` columns)
- `product_category_name_translation.csv` (`71` rows × `2` columns)

---

## 4. Target Variable Definition

- **Target Column:** `daily_delivered_revenue`
- **Date Reference:** `order_purchase_timestamp` (calendar date $d$)
- **Order Filter:** `order_status == "delivered"`
- **Value Field:** `order_items.price` (in `BRL`)

$$\text{daily\_delivered\_revenue}[d] = \sum_{i \in \text{DeliveredOrders}(d)} \text{price}_i$$

where $\text{DeliveredOrders}(d)$ denotes all order-item records belonging to orders with `order_status == "delivered"` purchased on calendar date $d$.

**Important Scope Notes & Limitations:**
- Only `order_items.price` is summed. **`freight_value` is excluded**, and **`payment_value` is not used** as a substitute.
- The target represents the **merchandise sales value of ultimately delivered orders, attributed retrospectively to the purchase date**.
- It is **not** accounting-recognized revenue, and final `delivered` status is determined retrospectively rather than being fully observable at purchase time / forecast origin.

---

## 5. Technology Stack

- **Language:** Python 3.13
- **Data & Computation:** `pandas`, `numpy`, `scipy`
- **Statistical Diagnostics:** `statsmodels` (`>=0.14.0`)
- **Visualization:** `matplotlib`, `seaborn`
- **Machine Learning & Forecasting:** `scikit-learn`, `xgboost`, `joblib`
- **Notebooks:** `jupyter`, `ipykernel`
- **Optional UI (planned):** `streamlit`

---

## 6. Project Structure

```text
olist-revenue-forecasting/
├── data/
│   ├── raw/                                  # Unmodified Olist CSV files (ignored by git)
│   ├── processed/
│   │   └── daily_delivered_revenue.csv       # Clean 594-day target series (ignored by git)
│   └── features/
│       └── supervised_features.csv           # 566-row x 32-col supervised dataset (ignored by git)
├── notebooks/
│   ├── 01_problem_definition.ipynb           # Task 01: Scope, target definition, config validation
│   ├── 02_data_understanding.ipynb           # Task 02: Schema, missingness, duplicates, key integrity
│   ├── 03_data_cleaning_revenue.ipynb        # Task 03: Time range selection & daily revenue construction
│   ├── 04_eda_time_series_diagnostics.ipynb  # Task 04: Trend, seasonality, HAC/Holm, ACF/PACF, ADF, sensitivity
│   ├── 05_feature_engineering.ipynb          # Task 05: Lag, shifted rolling, calendar & time_idx features
│   └── 06_model_training_validation.ipynb    # Task 06: Temporal split, 5-fold recursive validation & tuning
├── src/
│   ├── data/                                 # Reserved for reusable data modules
│   ├── features/
│   │   └── build_features.py                 # Reusable leakage-free feature engineering functions
│   ├── models/
│   │   └── train_models.py                   # Model grids, estimators, and expanding-window validation
│   ├── evaluation/
│   │   └── metrics.py                        # MAE, RMSE, and safe sMAPE implementations
│   └── forecasting/
│       └── recursive.py                      # Recursive 14-day inference feature builder & forecaster
├── models/                                   # Saved Validation-selected models (ridge, random_forest, xgboost)
├── reports/
│   ├── data_profile.md                       # Task 02 data profiling report
│   ├── data_cleaning_report.md               # Task 03 cleaning & target construction report
│   ├── eda_time_series_report.md             # Task 04 EDA & diagnostics report
│   ├── feature_engineering_report.md         # Task 05 feature engineering & leakage verification report
│   ├── model_training_report.md              # Task 06 model training & temporal validation report
│   ├── profiling/                            # Task 02–03 summary CSV tables
│   ├── eda/                                  # Task 04 PNG figures & diagnostic CSV tables
│   └── validation/                           # Task 06 validation metrics, predictions & PNG charts
├── config.json                               # Fixed research configuration & analysis date bounds
├── requirements.txt                          # Python dependencies
├── README.md                                 # Project documentation
└── .gitignore                                # Git ignore rules
```

---

## 7. Environment Setup (Windows PowerShell)

1. Navigate to the project root:

   ```powershell
   cd olist-revenue-forecasting
   ```

2. Create and activate the virtual environment:

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

3. Upgrade `pip` and install dependencies inside `.venv`:

   ```powershell
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```

4. Register the Jupyter kernel (if not already registered):

   ```powershell
   python -m ipykernel install --user --name olist-forecast --display-name "Python (Olist Forecast)"
   ```

---

## 8. Launching Jupyter Notebook

With `.venv` activated inside `olist-revenue-forecasting/`:

```powershell
jupyter notebook
```

Select the **Python (Olist Forecast)** kernel when running notebooks under `notebooks/`.

---

## 9. Project Status

- **Task 01 — Project Setup & Problem Definition:** Completed
- **Task 02 — Data Understanding & Data Profiling:** Completed
- **Task 03 — Data Cleaning & Daily Revenue Dataset Construction:** Completed (`594` days: `2017-01-05` to `2018-08-21`, total `13,105,072.33 BRL`)
- **Task 04 — EDA & Time Series Diagnostics:** Completed (validated end-to-end)
- **Task 05 — Feature Engineering & Supervised Dataset Construction:** Completed (`566` rows × `32` cols, `30` leakage-free features: `2017-02-02` to `2018-08-21`)
- **Task 06 — Model Training & Temporal Validation:** Completed (5-fold Expanding Window recursive 14-day validation; Ridge `alpha=0.1` leads on Validation; Test set held out)
- **Task 07–09 — Test Evaluation, Model Comparison & Pipeline:** Not started
