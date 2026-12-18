# Olist Revenue Forecasting Using Machine Learning

## 1. Project Description

This project implements a daily e-commerce revenue forecasting pipeline using supervised machine learning and classical time-series baselines on the **Olist Brazilian E-Commerce Public Dataset**.

- **Research Topic:** *"Nghiên cứu và ứng dụng các mô hình học máy trong dự báo doanh thu thương mại điện tử."*
- **Problem Type:** Time Series Forecasting, Supervised Learning, Regression
- **Forecast Frequency:** Daily (`D`)
- **Forecast Horizon:** 14 consecutive days
- **Currency:** Brazilian Real (`BRL`)

> **Data Notice:** The Olist Brazilian E-Commerce dataset used in this project is **public research data** from Kaggle and is **not** Beehexa internal company data.

---

## 2. Research Objective

The objective of this research is to formulate, engineer, and rigorously evaluate daily e-commerce merchandise revenue forecasting models over a 14-day horizon using chronological validation. Specifically, the study compares:

1. **Naive Forecast** (baseline)
2. **Seasonal Naive Forecast** (weekly seasonality baseline)
3. **Ridge Regression** (regularized linear model)
4. **Random Forest Regressor** (bagging ensemble)
5. **XGBoost Regressor** (gradient boosting ensemble)

Planned evaluation metrics: **MAE**, **RMSE**, and **sMAPE**.

---

## 3. Dataset Source

- **Dataset:** Brazilian E-Commerce Public Dataset by Olist
- **Source:** [Kaggle — Olist Brazilian E-Commerce](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce)

Core raw CSV files expected under `data/raw/` (downloaded separately in Task 02):
- `olist_orders_dataset.csv`
- `olist_order_items_dataset.csv`
- `olist_products_dataset.csv`
- `product_category_name_translation.csv`

---

## 4. Target Variable Definition

- **Target Column:** `daily_delivered_revenue`
- **Date Reference:** `order_purchase_timestamp` (calendar date $d$)
- **Order Filter:** `order_status == "delivered"`
- **Value Field:** `order_items.price` (in `BRL`)

$$\text{daily\_delivered\_revenue}[d] = \sum_{i \in I_{\text{delivered}}(d)} \text{price}_i$$

where $I_{\text{delivered}}(d)$ is the set of all order-item records whose associated order has `order_status == "delivered"` and purchase date `d` derived from `order_purchase_timestamp`.

**Important Scope Notes:**
- Only `price` is summed to measure merchandise sales value. `freight_value` is excluded, and `payment_value` is not used as a substitute for item revenue.
- This target represents the **merchandise sales value of ultimately delivered orders, attributed retrospectively to the purchase date**.
- It should **not** be interpreted as accounting-recognized revenue, and `delivered` status is **not** known at the exact time of purchase.

---

## 5. Technology Stack

- **Language:** Python 3.13
- **Data & Computation:** `pandas`, `numpy`
- **Visualization:** `matplotlib`, `seaborn`
- **Machine Learning & Forecasting:** `scikit-learn`, `xgboost`, `joblib`
- **Notebooks:** `jupyter`, `ipykernel`
- **Dashboard (planned):** `streamlit`

---

## 6. Project Structure

```text
olist-revenue-forecasting/
├── data/
│   ├── raw/                  # Unmodified Olist CSV files
│   ├── processed/            # Cleaned and aggregated daily series
│   └── features/             # Engineered feature datasets
├── notebooks/
│   └── 01_problem_definition.ipynb
├── src/
│   ├── data/                 # Data ingestion and aggregation modules
│   ├── features/             # Calendar, lag, and rolling feature builders
│   ├── models/               # Forecasting model definitions and training
│   ├── evaluation/           # Metric computation and backtesting
│   └── forecasting/          # Multi-step 14-day forecasting logic
├── models/                   # Saved model artifacts
├── reports/                  # Figures, tables, and experiment summaries
├── config.json               # Fixed research and experiment configuration
├── requirements.txt          # Python package dependencies
├── README.md                 # Project documentation
└── .gitignore                # Git ignore rules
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

Open `notebooks/01_problem_definition.ipynb` and select the **Python (Olist Forecast)** kernel.

---

## 9. Project Status

- **Current Task:** `Task 01 — Project Setup & Problem Definition` (Completed)
- **Upcoming Task:** `Task 02 — Data Understanding and Data Profiling`
