"""Non-mutating schema, business-rule, referential, target, and temporal validation."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.data.generate_synthetic_data import DEFAULT_CONFIG_PATH, PROJECT_ROOT, load_config

EXPECTED_SCHEMAS: dict[str, list[str]] = {
    "synthetic_products.csv": ["product_id", "category", "unit_price", "is_premium"],
    "synthetic_orders.csv": ["order_id", "order_date", "order_status", "payment_status", "is_promo_period"],
    "synthetic_order_items.csv": [
        "order_id",
        "order_item_seq",
        "product_id",
        "category",
        "quantity",
        "unit_price",
        "discount_amount",
    ],
    "daily_delivered_revenue.csv": ["date", "daily_delivered_revenue", "daily_order_count", "daily_item_count"],
}

EXPECTED_INTEGER_COLUMNS: dict[str, tuple[str, ...]] = {
    "synthetic_products.csv": ("unit_price", "is_premium"),
    "synthetic_orders.csv": ("is_promo_period",),
    "synthetic_order_items.csv": ("order_item_seq", "quantity", "unit_price", "discount_amount"),
    "daily_delivered_revenue.csv": ("daily_delivered_revenue", "daily_order_count", "daily_item_count"),
}

VALID_CATEGORIES = {"electronics", "fashion", "home_living", "beauty", "sports", "books_stationery"}
VALID_ORDER_STATUSES = {"delivered", "canceled", "shipped", "processing"}
VALID_PAYMENT_STATUSES = {"paid", "refunded", "failed", "pending"}


def get_target_config(config: dict[str, Any]) -> dict[str, Any]:
    """Return and validate the centralized target configuration block."""
    if "target" not in config or not isinstance(config["target"], dict):
        raise KeyError("config.json must define a 'target' dictionary.")

    target_cfg = config["target"]
    required = ("column", "date_column", "aggregation", "filters", "revenue_formula", "include_shipping_fee", "currency", "retrospective")
    missing = [k for k in required if k not in target_cfg]
    if missing:
        raise KeyError(f"Missing keys in config['target']: {missing}")

    filters = target_cfg["filters"]
    for fk in ("order_status_column", "order_status_value", "payment_status_column", "payment_status_value"):
        if fk not in filters:
            raise KeyError(f"Missing key '{fk}' in config['target']['filters']")

    # Enforce consistency with top-level compatibility keys
    if "target_column" in config and target_cfg["column"] != config["target_column"]:
        raise ValueError("config['target']['column'] does not match config['target_column']")
    if "date_column" in config and target_cfg["date_column"] != config["date_column"]:
        raise ValueError("config['target']['date_column'] does not match config['date_column']")
    if "currency" in config and target_cfg["currency"] != config["currency"]:
        raise ValueError("config['target']['currency'] does not match config['currency']")
    if "valid_order_status" in config and filters["order_status_value"] not in config["valid_order_status"]:
        raise ValueError("config['target']['filters']['order_status_value'] not in config['valid_order_status']")
    if target_cfg["include_shipping_fee"] is not False:
        raise ValueError("include_shipping_fee must be False for merchandise target")

    return target_cfg


def validate_schema(
    tables: dict[str, pd.DataFrame],
    config: dict[str, Any],
) -> tuple[pd.DataFrame, bool]:
    """Validate table names, column order, integer VND dtypes, and date parseability."""
    target_cfg = get_target_config(config)
    rows: list[dict[str, Any]] = []

    for table_name, expected_cols in EXPECTED_SCHEMAS.items():
        if table_name not in tables:
            rows.append({"table": table_name, "check": "table_present", "passed": False, "detail": "Table missing"})
            continue

        df = tables[table_name]
        actual_cols = list(df.columns)
        cols_ok = actual_cols == expected_cols
        rows.append({
            "table": table_name,
            "check": "columns_match",
            "passed": bool(cols_ok),
            "detail": f"expected={expected_cols}, actual={actual_cols}",
        })

        for int_col in EXPECTED_INTEGER_COLUMNS[table_name]:
            if int_col in df.columns:
                is_int = bool(np.issubdtype(df[int_col].dtype, np.integer))
                rows.append({
                    "table": table_name,
                    "check": f"integer_dtype:{int_col}",
                    "passed": is_int,
                    "detail": f"dtype={df[int_col].dtype}",
                })

    # Date parseability checks
    if "synthetic_orders.csv" in tables:
        dcol = target_cfg["date_column"]
        orders = tables["synthetic_orders.csv"]
        if dcol in orders.columns:
            parsed = pd.to_datetime(orders[dcol], format="%Y-%m-%d", errors="coerce")
            rows.append({
                "table": "synthetic_orders.csv",
                "check": f"date_parse:{dcol}",
                "passed": bool(parsed.notna().all()),
                "detail": f"invalid_count={int(parsed.isna().sum())}",
            })

    if "daily_delivered_revenue.csv" in tables:
        daily = tables["daily_delivered_revenue.csv"]
        tcol = target_cfg["column"]
        if "date" in daily.columns:
            parsed_d = pd.to_datetime(daily["date"], format="%Y-%m-%d", errors="coerce")
            rows.append({
                "table": "daily_delivered_revenue.csv",
                "check": "date_parse:date",
                "passed": bool(parsed_d.notna().all()),
                "detail": f"invalid_count={int(parsed_d.isna().sum())}",
            })
        rows.append({
            "table": "daily_delivered_revenue.csv",
            "check": f"target_column_present:{tcol}",
            "passed": bool(tcol in daily.columns),
            "detail": f"columns={list(daily.columns)}",
        })

    report_df = pd.DataFrame(rows)
    return report_df, bool(report_df["passed"].all())


def validate_business_rules(
    tables: dict[str, pd.DataFrame],
    config: dict[str, Any],
) -> tuple[pd.DataFrame, bool]:
    """Validate domain constraints without modifying any input DataFrame."""
    target_cfg = get_target_config(config)
    products = tables["synthetic_products.csv"]
    orders = tables["synthetic_orders.csv"]
    items = tables["synthetic_order_items.csv"]
    daily = tables["daily_delivered_revenue.csv"]

    start_dt = pd.Timestamp(config["analysis_start_date"])
    end_dt = pd.Timestamp(config["analysis_end_date"])
    date_col = target_cfg["date_column"]
    target_col = target_cfg["column"]

    o_dt = pd.to_datetime(orders[date_col], format="%Y-%m-%d", errors="coerce")
    d_dt = pd.to_datetime(daily["date"], format="%Y-%m-%d", errors="coerce")
    gross = items["quantity"] * items["unit_price"]

    checks = [
        ("products", "no_missing_values", int(products.isna().sum().sum())),
        ("orders", "no_missing_values", int(orders.isna().sum().sum())),
        ("order_items", "no_missing_values", int(items.isna().sum().sum())),
        ("daily_revenue", "no_missing_values", int(daily.isna().sum().sum())),
        ("products", "unit_price > 0", int((products["unit_price"] <= 0).sum())),
        ("products", "valid_categories", int((~products["category"].isin(VALID_CATEGORIES)).sum())),
        ("products", "is_premium in {0, 1}", int((~products["is_premium"].isin([0, 1])).sum())),
        ("orders", "valid_order_status", int((~orders["order_status"].isin(VALID_ORDER_STATUSES)).sum())),
        ("orders", "valid_payment_status", int((~orders["payment_status"].isin(VALID_PAYMENT_STATUSES)).sum())),
        ("orders", "is_promo_period in {0, 1}", int((~orders["is_promo_period"].isin([0, 1])).sum())),
        ("orders", "order_date within analysis bounds", int((o_dt.isna() | (o_dt < start_dt) | (o_dt > end_dt)).sum())),
        ("order_items", "quantity > 0", int((items["quantity"] <= 0).sum())),
        ("order_items", "unit_price > 0", int((items["unit_price"] <= 0).sum())),
        ("order_items", "discount_amount >= 0", int((items["discount_amount"] < 0).sum())),
        ("order_items", "discount_amount < quantity * unit_price", int((items["discount_amount"] >= gross).sum())),
        ("order_items", "valid_categories", int((~items["category"].isin(VALID_CATEGORIES)).sum())),
        ("daily_revenue", f"{target_col} >= 0", int((daily[target_col] < 0).sum())),
        ("daily_revenue", "daily_order_count >= 0", int((daily["daily_order_count"] < 0).sum())),
        ("daily_revenue", "daily_item_count >= 0", int((daily["daily_item_count"] < 0).sum())),
        ("daily_revenue", "date within analysis bounds", int((d_dt.isna() | (d_dt < start_dt) | (d_dt > end_dt)).sum())),
    ]

    report_df = pd.DataFrame(
        [
            {"table": tbl, "rule": rule, "violations": viol, "passed": viol == 0}
            for tbl, rule, viol in checks
        ]
    )
    return report_df, bool(report_df["passed"].all())


def validate_referential_integrity(
    products_df: pd.DataFrame,
    orders_df: pd.DataFrame,
    order_items_df: pd.DataFrame,
    daily_df: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, bool]:
    """Verify primary-key uniqueness and foreign-key referential integrity."""
    checks = [
        ("products.product_id PK unique", int(products_df["product_id"].duplicated().sum())),
        ("products.product_id PK non-null", int(products_df["product_id"].isna().sum())),
        ("orders.order_id PK unique", int(orders_df["order_id"].duplicated().sum())),
        ("orders.order_id PK non-null", int(orders_df["order_id"].isna().sum())),
        ("order_items.(order_id, order_item_seq) PK unique", int(order_items_df.duplicated(subset=["order_id", "order_item_seq"]).sum())),
        ("order_items.(order_id, order_item_seq) PK non-null", int(order_items_df[["order_id", "order_item_seq"]].isna().any(axis=1).sum())),
        ("FK order_items.order_id -> orders.order_id", int((~order_items_df["order_id"].isin(orders_df["order_id"])).sum())),
        ("FK order_items.product_id -> products.product_id", int((~order_items_df["product_id"].isin(products_df["product_id"])).sum())),
    ]
    if daily_df is not None:
        checks.extend([
            ("daily_revenue.date PK unique", int(daily_df["date"].duplicated().sum())),
            ("daily_revenue.date PK non-null", int(daily_df["date"].isna().sum())),
        ])

    report_df = pd.DataFrame(
        [{"check": name, "violations": viol, "passed": viol == 0} for name, viol in checks]
    )
    return report_df, bool(report_df["passed"].all())


def rebuild_daily_target(
    orders_df: pd.DataFrame,
    order_items_df: pd.DataFrame,
    config: dict[str, Any],
) -> pd.DataFrame:
    """Rebuild daily merchandise revenue strictly from config['target'] rules."""
    target_cfg = get_target_config(config)
    filters = target_cfg["filters"]

    date_col = target_cfg["date_column"]
    target_col = target_cfg["column"]
    os_col = filters["order_status_column"]
    os_val = filters["order_status_value"]
    ps_col = filters["payment_status_column"]
    ps_val = filters["payment_status_value"]

    eligible_orders = orders_df[
        (orders_df[os_col] == os_val) & (orders_df[ps_col] == ps_val)
    ][["order_id", date_col]].copy()

    eligible_items = order_items_df.merge(
        eligible_orders,
        on="order_id",
        how="inner",
        validate="many_to_one",
    )
    eligible_items["item_net_revenue"] = (
        eligible_items["quantity"].astype(np.int64) * eligible_items["unit_price"].astype(np.int64)
        - eligible_items["discount_amount"].astype(np.int64)
    ).astype(np.int64)

    grouped = (
        eligible_items.groupby(date_col, as_index=False)
        .agg(
            **{
                target_col: ("item_net_revenue", "sum"),
                "daily_order_count": ("order_id", "nunique"),
                "daily_item_count": ("quantity", "sum"),
            }
        )
        .rename(columns={date_col: "date"})
    )

    full_calendar = pd.DataFrame(
        {
            "date": pd.date_range(
                config["analysis_start_date"], config["analysis_end_date"], freq="D"
            ).strftime("%Y-%m-%d")
        }
    )
    rebuilt = full_calendar.merge(grouped, on="date", how="left")
    for col in (target_col, "daily_order_count", "daily_item_count"):
        rebuilt[col] = rebuilt[col].fillna(0).astype(np.int64)

    return rebuilt.sort_values("date").reset_index(drop=True)


def reconcile_daily_target(
    daily_df: pd.DataFrame,
    rebuilt_df: pd.DataFrame,
    config: dict[str, Any],
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Reconcile existing processed daily target against rebuilt raw target per day."""
    target_cfg = get_target_config(config)
    target_col = target_cfg["column"]

    merged = daily_df[["date", target_col]].merge(
        rebuilt_df[["date", target_col]],
        on="date",
        how="outer",
        suffixes=("_csv", "_rebuilt"),
    )
    csv_col = f"{target_col}_csv"
    reb_col = f"{target_col}_rebuilt"
    merged["missing_in_either"] = merged[csv_col].isna() | merged[reb_col].isna()
    merged[csv_col] = merged[csv_col].fillna(-1).astype(np.int64)
    merged[reb_col] = merged[reb_col].fillna(-1).astype(np.int64)
    merged["abs_diff"] = (merged[csv_col] - merged[reb_col]).abs().astype(np.int64)

    max_diff_idx = merged["abs_diff"].idxmax()
    summary = {
        "n_days_compared": int(len(merged)),
        "csv_total_vnd": int(daily_df[target_col].sum()),
        "rebuilt_total_vnd": int(rebuilt_df[target_col].sum()),
        "csv_mean_vnd": float(daily_df[target_col].mean()),
        "rebuilt_mean_vnd": float(rebuilt_df[target_col].mean()),
        "csv_median_vnd": float(daily_df[target_col].median()),
        "rebuilt_median_vnd": float(rebuilt_df[target_col].median()),
        "diff_days_count": int(((merged["abs_diff"] > 0) | merged["missing_in_either"]).sum()),
        "sum_abs_diff_vnd": int(merged["abs_diff"].sum()),
        "max_abs_diff_vnd": int(merged["abs_diff"].max()),
        "max_diff_date": str(merged.loc[max_diff_idx, "date"]) if merged["abs_diff"].max() > 0 else None,
        "exact_match": bool((merged["abs_diff"] == 0).all() and not merged["missing_in_either"].any()),
    }
    return summary, merged


def validate_temporal_integrity(
    daily_df: pd.DataFrame,
    config: dict[str, Any],
) -> tuple[dict[str, Any], bool]:
    """Verify strict daily continuity, ascending order, no gaps/duplicates, and valid target."""
    target_cfg = get_target_config(config)
    target_col = target_cfg["column"]

    dates_dt = pd.to_datetime(daily_df["date"], format="%Y-%m-%d", errors="coerce")
    expected_dates = pd.date_range(config["analysis_start_date"], config["analysis_end_date"], freq="D")

    parse_ok = bool(dates_dt.notna().all())
    sorted_asc = bool(dates_dt.is_monotonic_increasing) if parse_ok else False
    dup_dates = int(daily_df["date"].duplicated().sum())
    missing_dates = sorted(set(expected_dates.strftime("%Y-%m-%d")) - set(daily_df["date"]))
    extra_dates = sorted(set(daily_df["date"]) - set(expected_dates.strftime("%Y-%m-%d")))

    step_diffs = dates_dt.diff().dropna().dt.days if parse_ok and len(dates_dt) > 1 else pd.Series(dtype=int)
    all_one_day_steps = bool((step_diffs == 1).all()) if len(step_diffs) > 0 else False

    target_nulls = int(daily_df[target_col].isna().sum())
    target_negative = int((daily_df[target_col] < 0).sum())
    target_is_int = bool(np.issubdtype(daily_df[target_col].dtype, np.integer))

    passed = (
        parse_ok
        and sorted_asc
        and dup_dates == 0
        and len(missing_dates) == 0
        and len(extra_dates) == 0
        and all_one_day_steps
        and target_nulls == 0
        and target_negative == 0
        and target_is_int
    )
    summary = {
        "n_rows": int(len(daily_df)),
        "expected_days": int(len(expected_dates)),
        "start_date": str(daily_df["date"].iloc[0]) if len(daily_df) else None,
        "end_date": str(daily_df["date"].iloc[-1]) if len(daily_df) else None,
        "sorted_ascending": sorted_asc,
        "duplicate_dates": dup_dates,
        "missing_dates_count": len(missing_dates),
        "missing_dates_sample": missing_dates[:10],
        "extra_dates_count": len(extra_dates),
        "all_consecutive_1_day_steps": all_one_day_steps,
        "target_nulls": target_nulls,
        "target_negative": target_negative,
        "target_is_integer_vnd": target_is_int,
        "passed": passed,
    }
    return summary, passed
