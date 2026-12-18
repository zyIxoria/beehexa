"""Reproducible synthetic e-commerce dataset generator (NovaCommerce V2 simulation).

Generates 5-year relational synthetic transaction tables (products, orders, order_items)
plus the aggregated daily delivered revenue series using integer VND currency
and deterministic random seed control.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.json"

CATEGORY_SPECS: list[dict[str, Any]] = [
    {
        "category": "electronics",
        "n_skus": 20,
        "min_price": 250_000,
        "max_price": 4_500_000,
        "demand_share": 0.18,
        "promo_sensitivity": 1.35,
    },
    {
        "category": "fashion",
        "n_skus": 24,
        "min_price": 150_000,
        "max_price": 1_200_000,
        "demand_share": 0.24,
        "promo_sensitivity": 1.50,
    },
    {
        "category": "home_living",
        "n_skus": 22,
        "min_price": 120_000,
        "max_price": 2_200_000,
        "demand_share": 0.18,
        "promo_sensitivity": 1.20,
    },
    {
        "category": "beauty",
        "n_skus": 20,
        "min_price": 100_000,
        "max_price": 1_100_000,
        "demand_share": 0.18,
        "promo_sensitivity": 1.35,
    },
    {
        "category": "sports",
        "n_skus": 16,
        "min_price": 180_000,
        "max_price": 2_500_000,
        "demand_share": 0.12,
        "promo_sensitivity": 1.15,
    },
    {
        "category": "books_stationery",
        "n_skus": 18,
        "min_price": 50_000,
        "max_price": 450_000,
        "demand_share": 0.10,
        "promo_sensitivity": 1.05,
    },
]

WEEKDAY_TRAFFIC_MULTIPLIERS: dict[int, float] = {
    0: 1.06,  # Monday
    1: 1.04,  # Tuesday
    2: 1.03,  # Wednesday
    3: 1.05,  # Thursday
    4: 1.12,  # Friday
    5: 0.84,  # Saturday
    6: 0.86,  # Sunday
}

MONTHLY_SEASONAL_ANCHORS: np.ndarray = np.array(
    [0.92, 0.88, 0.96, 0.99, 1.02, 1.05, 1.01, 0.99, 1.04, 1.08, 1.17, 1.21],
    dtype=float,
)

# Exact Lunar New Year (Mung 1 Tet) dates across 2021-2025
TET_DATES: dict[int, str] = {
    2021: "2021-02-12",
    2022: "2022-02-01",
    2023: "2023-01-22",
    2024: "2024-02-10",
    2025: "2025-01-29",
}


def load_config(config_path: Path | str = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    """Load research configuration from JSON."""
    with Path(config_path).open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _round_to_nearest_unit(values: np.ndarray, unit: int = 1000) -> np.ndarray:
    """Round numeric array to nearest integer multiple of `unit` VND."""
    return (np.rint(values / unit) * unit).astype(np.int64)


def build_product_catalog(
    rng: np.random.Generator,
    unit_rounding: int = 1000,
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Build the 120-SKU catalog with integer VND prices and internal SKU weights."""
    rows: list[dict[str, Any]] = []
    sku_weights_by_cat: dict[str, np.ndarray] = {}
    sku_idx = 1

    for spec in CATEGORY_SPECS:
        n_skus = int(spec["n_skus"])
        log_low = np.log(spec["min_price"])
        log_high = np.log(spec["max_price"])
        raw_prices = np.exp(rng.uniform(log_low, log_high, size=n_skus))
        prices = _round_to_nearest_unit(raw_prices, unit=unit_rounding)
        prices = np.clip(prices, spec["min_price"], spec["max_price"]).astype(np.int64)

        premium_cutoff = np.quantile(prices, 0.75)
        is_premium = (prices >= premium_cutoff).astype(np.int64)

        weights = rng.dirichlet(np.full(n_skus, 1.6))
        sku_weights_by_cat[spec["category"]] = weights

        for i in range(n_skus):
            rows.append(
                {
                    "product_id": f"SYN_PROD_{sku_idx:04d}",
                    "category": spec["category"],
                    "unit_price": int(prices[i]),
                    "is_premium": int(is_premium[i]),
                }
            )
            sku_idx += 1

    products_df = pd.DataFrame(rows)
    products_df["unit_price"] = products_df["unit_price"].astype(np.int64)
    products_df["is_premium"] = products_df["is_premium"].astype(np.int64)
    return products_df, sku_weights_by_cat


def _fourth_friday_of_november(year: int) -> pd.Timestamp:
    """Return the exact Black Friday date (4th Friday of November) for a given year."""
    nov1 = pd.Timestamp(f"{year}-11-01")
    # weekday(): Monday=0..Friday=4
    offset_to_first_fri = (4 - nov1.day_of_week) % 7
    first_fri = nov1 + pd.Timedelta(days=offset_to_first_fri)
    return first_fri + pd.Timedelta(days=21)


def _build_promo_and_holiday_schedule(dates: pd.DatetimeIndex) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return promotion multipliers, post-promo hangovers, and holiday/regime multipliers."""
    n_days = len(dates)
    promo_mult = np.ones(n_days, dtype=float)
    holiday_mult = np.ones(n_days, dtype=float)
    is_major_promo_end = np.zeros(n_days, dtype=bool)

    date_to_idx = {dt: idx for idx, dt in enumerate(dates)}
    years = sorted({int(dt.year) for dt in dates})

    def _apply_promo(start_dt: pd.Timestamp, length: int, mult: float, major: bool = False) -> None:
        for offset in range(length):
            cur = start_dt + pd.Timedelta(days=offset)
            if cur in date_to_idx:
                idx = date_to_idx[cur]
                promo_mult[idx] = max(promo_mult[idx], mult)
        if major:
            end_dt = start_dt + pd.Timedelta(days=length - 1)
            if end_dt in date_to_idx:
                is_major_promo_end[date_to_idx[end_dt]] = True

    def _apply_holiday(start_dt: pd.Timestamp, length: int, mult: float) -> None:
        for offset in range(length):
            cur = start_dt + pd.Timedelta(days=offset)
            if cur in date_to_idx:
                idx = date_to_idx[cur]
                holiday_mult[idx] *= mult

    for year in years:
        # 1. Lunar New Year (Tet) pre-holiday shopping rush and Tet logistics pause
        if year in TET_DATES:
            tet_dt = pd.Timestamp(TET_DATES[year])
            # Pre-Tet ramp (+18% to +32% from Tet-20d to Tet-5d)
            for d_rel in range(-20, -4):
                cur = tet_dt + pd.Timedelta(days=d_rel)
                if cur in date_to_idx:
                    idx = date_to_idx[cur]
                    ramp = 1.18 + 0.14 * ((d_rel + 20) / 15.0)
                    holiday_mult[idx] *= ramp
                    if -14 <= d_rel <= -8:
                        promo_mult[idx] = max(promo_mult[idx], 1.24)
            # Tet logistics slowdown (Tet-2d to Tet+5d)
            for d_rel, mult in [(-2, 0.72), (-1, 0.52), (0, 0.36), (1, 0.38), (2, 0.42), (3, 0.54), (4, 0.68), (5, 0.82)]:
                cur = tet_dt + pd.Timedelta(days=d_rel)
                if cur in date_to_idx:
                    holiday_mult[date_to_idx[cur]] *= mult

        # 2. National Holidays & Cultural Shopping Days
        _apply_holiday(pd.Timestamp(f"{year}-04-30"), 2, 0.86)  # Reunification / Labor Day travel dip
        _apply_holiday(pd.Timestamp(f"{year}-09-02"), 2, 0.90)  # National Day dip
        _apply_promo(pd.Timestamp(f"{year}-03-08"), 1, 1.22)     # Women's Day mini campaign
        _apply_promo(pd.Timestamp(f"{year}-10-20"), 1, 1.24)     # VN Women's Day mini campaign

        # 3. Double-Date Campaigns & Quarterly Flash Sales (intensifying slightly in mature years)
        maturity_bump = 0.02 * max(0, year - 2021)
        _apply_promo(pd.Timestamp(f"{year}-03-03"), 1, 1.32 + maturity_bump)
        _apply_promo(pd.Timestamp(f"{year}-06-06"), 1, 1.36 + maturity_bump)
        _apply_promo(pd.Timestamp(f"{year}-09-09"), 1, 1.38 + maturity_bump)
        _apply_promo(pd.Timestamp(f"{year}-10-10"), 1, 1.42 + maturity_bump)

        _apply_promo(pd.Timestamp(f"{year}-03-29"), 2, 1.28 + maturity_bump)
        _apply_promo(pd.Timestamp(f"{year}-06-28"), 2, 1.30 + maturity_bump)
        _apply_promo(pd.Timestamp(f"{year}-09-28"), 2, 1.32 + maturity_bump)
        _apply_promo(pd.Timestamp(f"{year}-12-27"), 2, 1.30 + maturity_bump)

        # 4. Q4 Mega Events
        _apply_promo(pd.Timestamp(f"{year}-11-11"), 3, 1.56 + maturity_bump, major=True)
        bf_start = _fourth_friday_of_november(year) - pd.Timedelta(days=1)  # Thu-Sun Black Friday week
        _apply_promo(bf_start, 4, 1.74 + maturity_bump, major=True)
        _apply_promo(pd.Timestamp(f"{year}-12-12"), 3, 1.58 + maturity_bump, major=True)

    # 5. Isolated non-calendar operational / demand anomalies across 5 years
    # Q3/2021 pandemic fulfillment bottleneck (~3 weeks)
    _apply_holiday(pd.Timestamp("2021-08-05"), 21, 0.78)
    # Mid-2023 viral flash-sale surge (2 days)
    _apply_holiday(pd.Timestamp("2023-07-18"), 2, 1.42)
    # Q2/2025 brief courier disruption (4 days)
    _apply_holiday(pd.Timestamp("2025-05-14"), 4, 0.84)

    hangover_mult = np.ones(n_days, dtype=float)
    hangover_weights = (0.89, 0.92, 0.95)
    for idx in np.where(is_major_promo_end)[0]:
        for offset, factor in enumerate(hangover_weights, start=1):
            target = idx + offset
            if target < n_days and promo_mult[target] == 1.0:
                hangover_mult[target] = min(hangover_mult[target], factor)

    return promo_mult, hangover_mult, holiday_mult


def _compute_daily_seasonality(dates: pd.DatetimeIndex) -> np.ndarray:
    """Compute smooth annual seasonal curve interpolated across mid-month anchors + payday peaks."""
    day_of_year = dates.day_of_year.to_numpy(dtype=float)
    anchor_days = np.linspace(15.0, 350.0, 12)
    ext_days = np.concatenate(([anchor_days[-1] - 365.25], anchor_days, [anchor_days[0] + 365.25]))
    ext_vals = np.concatenate(([MONTHLY_SEASONAL_ANCHORS[-1]], MONTHLY_SEASONAL_ANCHORS, [MONTHLY_SEASONAL_ANCHORS[0]]))
    seasonal = np.interp(day_of_year, ext_days, ext_vals)

    dom = dates.day.to_numpy()
    payday_mult = np.where((dom >= 1) & (dom <= 5), 1.07, np.where((dom >= 15) & (dom <= 17), 1.05, 1.00))
    return seasonal * payday_mult


def _compute_daily_trend(dates: pd.DatetimeIndex) -> np.ndarray:
    """Compute multi-regime 2021-2025 macro demand trajectory (growth, slowdown, recovery, maturity).

    Piecewise smooth interpolation over anchor dates reflecting:
    - 2021: rapid digital expansion (1.05 -> 1.50)
    - 2022: post-pandemic offline reopening contraction (1.50 -> 1.12 -> 1.18)
    - 2023: stabilization and renewed growth (1.18 -> 1.48)
    - 2024: sustained expansion (1.48 -> 1.80)
    - 2025: mature moderation and gentle late softening (1.80 -> 1.88 -> 1.78)
    """
    anchors = [
        ("2021-01-01", 1.05),
        ("2021-06-30", 1.34),
        ("2021-12-31", 1.50),
        ("2022-04-01", 1.28),
        ("2022-08-15", 1.12),
        ("2022-12-31", 1.18),
        ("2023-06-30", 1.28),
        ("2023-12-31", 1.48),
        ("2024-06-30", 1.64),
        ("2024-12-31", 1.80),
        ("2025-06-30", 1.88),
        ("2025-12-31", 1.78),
    ]
    start_ts = dates[0]
    anchor_x = np.array([(pd.Timestamp(d) - start_ts).days for d, _ in anchors], dtype=float)
    anchor_y = np.array([v for _, v in anchors], dtype=float)
    day_x = (dates - start_ts).days.to_numpy(dtype=float)
    return np.interp(day_x, anchor_x, anchor_y)


def generate_daily_plan(
    dates: pd.DatetimeIndex,
    rng: np.random.Generator,
    base_orders_start: float = 120.0,
) -> pd.DataFrame:
    """Simulate 5-year daily order traffic, holidays, promo schedule, AR(1) shocks, and spike orders."""
    n_days = len(dates)
    trend = _compute_daily_trend(dates)
    weekly = np.array([WEEKDAY_TRAFFIC_MULTIPLIERS[int(d.day_of_week)] for d in dates], dtype=float)
    # Slight weekend catch-up in later mature years (2024-2025)
    years_elapsed = np.clip((dates.year.to_numpy(dtype=float) - 2021.0) / 4.0, 0.0, 1.0)
    is_weekend_arr = dates.day_of_week.to_numpy() >= 5
    weekly = np.where(is_weekend_arr, weekly + 0.04 * years_elapsed, weekly)

    seasonal = _compute_daily_seasonality(dates)
    promo_mult, hangover_mult, holiday_mult = _build_promo_and_holiday_schedule(dates)

    # AR(1) latent demand shock with gentle volatility clustering: z_t = 0.48 * z_{t-1} + eta_t
    phi = 0.48
    sigma_eta = 0.095
    z = np.zeros(n_days, dtype=float)
    z[0] = rng.normal(0.0, sigma_eta / np.sqrt(1.0 - phi**2))
    eta = rng.normal(0.0, sigma_eta, size=n_days)
    # Slightly higher volatility during 2021-2022 transition
    vol_regime = np.where(dates.year.to_numpy() <= 2022, 1.15, 0.95)
    for t in range(1, n_days):
        z[t] = phi * z[t - 1] + eta[t] * vol_regime[t]

    expected_orders = (
        base_orders_start
        * trend
        * weekly
        * seasonal
        * promo_mult
        * hangover_mult
        * holiday_mult
        * np.exp(z)
    )

    theta = 32.0
    gamma_rates = rng.gamma(shape=theta, scale=expected_orders / theta)
    normal_order_counts = rng.poisson(lam=gamma_rates).astype(np.int64)
    normal_order_counts = np.maximum(normal_order_counts, 5)

    # Occasional wholesale/high-value spike events (~1.5% of days -> 1..3 extra orders)
    spike_flags = rng.random(n_days) < 0.015
    spike_order_counts = np.where(spike_flags, rng.integers(1, 4, size=n_days), 0).astype(np.int64)

    return pd.DataFrame(
        {
            "order_date": dates,
            "is_promo_period": (promo_mult > 1.0).astype(np.int64),
            "promo_mult": promo_mult,
            "normal_order_count": normal_order_counts,
            "spike_order_count": spike_order_counts,
        }
    )


def _sample_order_statuses(
    n_orders: int,
    is_promo: bool,
    is_disruption: bool,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample consistent order_status and payment_status arrays for one day."""
    if is_disruption:
        probs = np.array([0.875, 0.090, 0.020, 0.015])
    elif is_promo:
        probs = np.array([0.910, 0.070, 0.012, 0.008])
    else:
        probs = np.array([0.935, 0.045, 0.012, 0.008])

    statuses = rng.choice(
        ["delivered", "canceled", "shipped", "processing"],
        size=n_orders,
        p=probs,
    )
    payments = np.empty(n_orders, dtype=object)

    delivered_mask = statuses == "delivered"
    canceled_mask = statuses == "canceled"
    in_transit_mask = ~(delivered_mask | canceled_mask)

    payments[delivered_mask] = "paid"
    if np.any(canceled_mask):
        payments[canceled_mask] = rng.choice(
            ["refunded", "failed"],
            size=int(np.sum(canceled_mask)),
            p=[0.70, 0.30],
        )
    if np.any(in_transit_mask):
        payments[in_transit_mask] = rng.choice(
            ["paid", "pending"],
            size=int(np.sum(in_transit_mask)),
            p=[0.85, 0.15],
        )

    return statuses, payments


def _simulate_orders_and_items(
    daily_plan: pd.DataFrame,
    products_df: pd.DataFrame,
    sku_weights_by_cat: dict[str, np.ndarray],
    rng: np.random.Generator,
    discount_rounding: int = 1000,
    annual_price_drift_rate: float = 0.022,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate order-level and item-level synthetic records from daily plan."""
    categories = [spec["category"] for spec in CATEGORY_SPECS]
    base_cat_shares = np.array([spec["demand_share"] for spec in CATEGORY_SPECS], dtype=float)
    promo_sens = np.array([spec["promo_sensitivity"] for spec in CATEGORY_SPECS], dtype=float)

    cat_product_ids: dict[str, np.ndarray] = {}
    cat_prices: dict[str, np.ndarray] = {}
    for cat in categories:
        sub = products_df[products_df["category"] == cat]
        cat_product_ids[cat] = sub["product_id"].to_numpy()
        cat_prices[cat] = sub["unit_price"].to_numpy(dtype=np.int64)

    premium_df = products_df[products_df["is_premium"] == 1]
    premium_ids = premium_df["product_id"].to_numpy()
    premium_cats = premium_df["category"].to_numpy()
    premium_prices = premium_df["unit_price"].to_numpy(dtype=np.int64)

    order_id_chunks: list[np.ndarray] = []
    order_date_chunks: list[np.ndarray] = []
    order_status_chunks: list[np.ndarray] = []
    payment_status_chunks: list[np.ndarray] = []
    order_promo_chunks: list[np.ndarray] = []

    item_order_id_chunks: list[np.ndarray] = []
    item_seq_chunks: list[np.ndarray] = []
    item_prod_id_chunks: list[np.ndarray] = []
    item_cat_chunks: list[np.ndarray] = []
    item_qty_chunks: list[np.ndarray] = []
    item_price_chunks: list[np.ndarray] = []
    item_disc_chunks: list[np.ndarray] = []

    next_order_num = 1
    disrupt_start = pd.Timestamp("2021-08-05")
    disrupt_end = pd.Timestamp("2021-08-25")

    for row in daily_plan.itertuples(index=False):
        dt = row.order_date
        dt_str = dt.strftime("%Y-%m-%d")
        is_weekend = dt.day_of_week >= 5
        is_promo = bool(row.is_promo_period)
        is_disruption = disrupt_start <= dt <= disrupt_end

        # Gentle multi-year unit price indexation from 2021 baseline
        years_since_2021 = max(0, dt.year - 2021)
        price_index = (1.0 + annual_price_drift_rate) ** years_since_2021

        n_norm = int(row.normal_order_count)
        n_spike = int(row.spike_order_count)
        total_day_orders = n_norm + n_spike
        if total_day_orders == 0:
            continue

        day_order_nums = np.arange(next_order_num, next_order_num + total_day_orders, dtype=np.int64)
        next_order_num += total_day_orders
        day_order_ids = np.array([f"SYN_ORD_{num:07d}" for num in day_order_nums], dtype=object)

        norm_statuses, norm_payments = _sample_order_statuses(
            n_norm, is_promo=is_promo, is_disruption=is_disruption, rng=rng
        )
        if n_spike > 0:
            day_statuses = np.concatenate([norm_statuses, np.full(n_spike, "delivered", dtype=object)])
            day_payments = np.concatenate([norm_payments, np.full(n_spike, "paid", dtype=object)])
        else:
            day_statuses = norm_statuses
            day_payments = norm_payments

        order_id_chunks.append(day_order_ids)
        order_date_chunks.append(np.full(total_day_orders, dt_str, dtype=object))
        order_status_chunks.append(day_statuses)
        payment_status_chunks.append(day_payments)
        order_promo_chunks.append(np.full(total_day_orders, int(row.is_promo_period), dtype=np.int64))

        if n_norm > 0:
            # Slight basket deepening across mature years and promo periods
            single_drop = 0.012 * years_since_2021 + (0.04 if is_promo else 0.0)
            p1 = (0.66 if is_weekend else 0.62) - single_drop
            p2 = 0.23 + 0.55 * single_drop
            p3 = 0.08 + 0.30 * single_drop
            p4 = max(0.01, 1.0 - p1 - p2 - p3)
            basket_probs = np.array([p1, p2, p3, p4], dtype=float)
            basket_probs /= basket_probs.sum()

            n_items_per_order = rng.choice([1, 2, 3, 4], size=n_norm, p=basket_probs)
            total_norm_items = int(np.sum(n_items_per_order))
            norm_order_ids = np.repeat(day_order_ids[:n_norm], n_items_per_order)
            norm_seq = np.concatenate([np.arange(1, k + 1, dtype=np.int64) for k in n_items_per_order])

            cat_weights = base_cat_shares.copy()
            if is_promo:
                cat_weights *= promo_sens
            if is_weekend:
                cat_weights *= np.array([0.88, 1.06, 0.98, 1.02, 0.96, 1.12])
            cat_weights /= cat_weights.sum()

            cat_indices = rng.choice(len(categories), size=total_norm_items, p=cat_weights)
            norm_cats = np.empty(total_norm_items, dtype=object)
            norm_prod_ids = np.empty(total_norm_items, dtype=object)
            norm_base_prices = np.empty(total_norm_items, dtype=np.int64)

            for c_idx, cat_name in enumerate(categories):
                mask = cat_indices == c_idx
                cnt = int(np.sum(mask))
                if cnt == 0:
                    continue
                picked = rng.choice(
                    len(cat_product_ids[cat_name]),
                    size=cnt,
                    p=sku_weights_by_cat[cat_name],
                )
                norm_cats[mask] = cat_name
                norm_prod_ids[mask] = cat_product_ids[cat_name][picked]
                norm_base_prices[mask] = cat_prices[cat_name][picked]

            norm_unit_prices = _round_to_nearest_unit(norm_base_prices * price_index, unit=discount_rounding)
            norm_unit_prices = np.maximum(norm_unit_prices, discount_rounding).astype(np.int64)

            norm_qty = rng.choice([1, 2, 3, 4, 5], size=total_norm_items, p=[0.80, 0.14, 0.04, 0.015, 0.005]).astype(
                np.int64
            )
            norm_gross = norm_qty * norm_unit_prices

            if is_promo:
                has_disc = rng.random(total_norm_items) < 0.80
                disc_rate = rng.uniform(0.10, 0.24, size=total_norm_items)
                deep_mask = rng.random(total_norm_items) < 0.12
                disc_rate = np.where(deep_mask, rng.uniform(0.24, 0.40, size=total_norm_items), disc_rate)
                disc_rate = np.clip(disc_rate, 0.0, 0.45)
            else:
                has_disc = rng.random(total_norm_items) < 0.35
                disc_rate = rng.uniform(0.02, 0.08, size=total_norm_items)

            raw_disc = np.where(has_disc, norm_gross * disc_rate, 0.0)
            norm_disc = _round_to_nearest_unit(raw_disc, unit=discount_rounding)
            norm_disc = np.clip(norm_disc, 0, np.maximum(0, norm_gross - discount_rounding)).astype(np.int64)
            norm_disc = np.minimum(norm_disc, norm_gross - 1).astype(np.int64)

            item_order_id_chunks.append(norm_order_ids)
            item_seq_chunks.append(norm_seq)
            item_prod_id_chunks.append(norm_prod_ids)
            item_cat_chunks.append(norm_cats)
            item_qty_chunks.append(norm_qty)
            item_price_chunks.append(norm_unit_prices)
            item_disc_chunks.append(norm_disc)

        if n_spike > 0:
            spike_n_items = rng.integers(1, 3, size=n_spike)
            total_spike_items = int(np.sum(spike_n_items))
            spike_order_ids = np.repeat(day_order_ids[n_norm:], spike_n_items)
            spike_seq = np.concatenate([np.arange(1, k + 1, dtype=np.int64) for k in spike_n_items])
            picked_prem = rng.integers(0, len(premium_ids), size=total_spike_items)
            spike_prod_ids = premium_ids[picked_prem]
            spike_cats = premium_cats[picked_prem]
            spike_unit_prices = _round_to_nearest_unit(
                premium_prices[picked_prem] * price_index, unit=discount_rounding
            )
            spike_unit_prices = np.maximum(spike_unit_prices, discount_rounding).astype(np.int64)
            spike_qty = rng.integers(3, 6, size=total_spike_items, dtype=np.int64)
            spike_gross = spike_qty * spike_unit_prices
            spike_disc_rate = rng.uniform(0.05, 0.12, size=total_spike_items)
            spike_disc = _round_to_nearest_unit(spike_gross * spike_disc_rate, unit=discount_rounding)
            spike_disc = np.clip(spike_disc, 0, spike_gross - 1).astype(np.int64)

            item_order_id_chunks.append(spike_order_ids)
            item_seq_chunks.append(spike_seq)
            item_prod_id_chunks.append(spike_prod_ids)
            item_cat_chunks.append(spike_cats)
            item_qty_chunks.append(spike_qty)
            item_price_chunks.append(spike_unit_prices)
            item_disc_chunks.append(spike_disc)

    orders_df = pd.DataFrame(
        {
            "order_id": np.concatenate(order_id_chunks),
            "order_date": np.concatenate(order_date_chunks),
            "order_status": np.concatenate(order_status_chunks),
            "payment_status": np.concatenate(payment_status_chunks),
            "is_promo_period": np.concatenate(order_promo_chunks).astype(np.int64),
        }
    )

    order_items_df = pd.DataFrame(
        {
            "order_id": np.concatenate(item_order_id_chunks),
            "order_item_seq": np.concatenate(item_seq_chunks).astype(np.int64),
            "product_id": np.concatenate(item_prod_id_chunks),
            "category": np.concatenate(item_cat_chunks),
            "quantity": np.concatenate(item_qty_chunks).astype(np.int64),
            "unit_price": np.concatenate(item_price_chunks).astype(np.int64),
            "discount_amount": np.concatenate(item_disc_chunks).astype(np.int64),
        }
    )

    return orders_df, order_items_df


def aggregate_daily_delivered_revenue(
    orders_df: pd.DataFrame,
    order_items_df: pd.DataFrame,
    start_date: str,
    end_date: str,
    valid_statuses: list[str] | None = None,
    valid_payment_statuses: list[str] | None = None,
) -> pd.DataFrame:
    """Aggregate retrospective daily merchandise revenue for delivered and paid orders."""
    statuses = valid_statuses or ["delivered"]
    payment_statuses = valid_payment_statuses or ["paid"]
    delivered_orders = orders_df[
        orders_df["order_status"].isin(statuses)
        & orders_df["payment_status"].isin(payment_statuses)
    ][["order_id", "order_date"]].copy()

    delivered_items = order_items_df.merge(
        delivered_orders,
        on="order_id",
        how="inner",
        validate="many_to_one",
    )
    delivered_items["line_revenue"] = (
        delivered_items["quantity"].astype(np.int64)
        * delivered_items["unit_price"].astype(np.int64)
        - delivered_items["discount_amount"].astype(np.int64)
    ).astype(np.int64)

    grouped = (
        delivered_items.groupby("order_date", as_index=False)
        .agg(
            daily_delivered_revenue=("line_revenue", "sum"),
            daily_order_count=("order_id", "nunique"),
            daily_item_count=("quantity", "sum"),
        )
        .rename(columns={"order_date": "date"})
    )

    full_calendar = pd.DataFrame(
        {"date": pd.date_range(start_date, end_date, freq="D").strftime("%Y-%m-%d")}
    )
    daily_df = full_calendar.merge(grouped, on="date", how="left")
    for col in ("daily_delivered_revenue", "daily_order_count", "daily_item_count"):
        daily_df[col] = daily_df[col].fillna(0).astype(np.int64)

    return daily_df


def validate_synthetic_dataset(
    products_df: pd.DataFrame,
    orders_df: pd.DataFrame,
    order_items_df: pd.DataFrame,
    daily_df: pd.DataFrame,
    start_date: str,
    end_date: str,
) -> dict[str, Any]:
    """Run strict integrity, key, integer-VND, and revenue-reconciliation checks."""
    for name, df in (
        ("products", products_df),
        ("orders", orders_df),
        ("order_items", order_items_df),
        ("daily_revenue", daily_df),
    ):
        if df.isna().any().any():
            raise ValueError(f"Null values detected in {name}")

    if products_df["product_id"].duplicated().any():
        raise ValueError("Duplicate product_id in products_df")
    if orders_df["order_id"].duplicated().any():
        raise ValueError("Duplicate order_id in orders_df")
    if order_items_df.duplicated(subset=["order_id", "order_item_seq"]).any():
        raise ValueError("Duplicate (order_id, order_item_seq) in order_items_df")

    if not order_items_df["order_id"].isin(orders_df["order_id"]).all():
        raise ValueError("Orphan order_id in order_items_df")
    if not order_items_df["product_id"].isin(products_df["product_id"]).all():
        raise ValueError("Orphan product_id in order_items_df")

    for col in ("quantity", "unit_price", "discount_amount"):
        if not np.issubdtype(order_items_df[col].dtype, np.integer):
            raise TypeError(f"Expected integer dtype for order_items.{col}, got {order_items_df[col].dtype}")
    if not np.issubdtype(daily_df["daily_delivered_revenue"].dtype, np.integer):
        raise TypeError("Expected integer dtype for daily_delivered_revenue")

    if (order_items_df["quantity"] < 1).any():
        raise ValueError("quantity < 1 detected")
    if (order_items_df["unit_price"] <= 0).any():
        raise ValueError("unit_price <= 0 detected")

    gross = order_items_df["quantity"] * order_items_df["unit_price"]
    if (order_items_df["discount_amount"] < 0).any():
        raise ValueError("Negative discount_amount detected")
    if (order_items_df["discount_amount"] >= gross).any():
        raise ValueError("discount_amount >= quantity * unit_price detected")

    expected_dates = pd.date_range(start_date, end_date, freq="D").strftime("%Y-%m-%d").tolist()
    if daily_df["date"].tolist() != expected_dates:
        raise ValueError("Daily calendar is not continuous or does not match configured date range")

    delivered_ids = set(
        orders_df.loc[
            (orders_df["order_status"] == "delivered")
            & (orders_df["payment_status"] == "paid"),
            "order_id",
        ]
    )
    deliv_items = order_items_df[order_items_df["order_id"].isin(delivered_ids)]
    expected_total_rev = int(
        (deliv_items["quantity"] * deliv_items["unit_price"] - deliv_items["discount_amount"]).sum()
    )
    actual_total_rev = int(daily_df["daily_delivered_revenue"].sum())
    if expected_total_rev != actual_total_rev:
        raise ValueError(
            f"Revenue mismatch: daily sum {actual_total_rev} != delivered items sum {expected_total_rev}"
        )

    rev_series = daily_df["daily_delivered_revenue"]
    return {
        "n_products": int(len(products_df)),
        "n_orders": int(len(orders_df)),
        "n_order_items": int(len(order_items_df)),
        "n_days": int(len(daily_df)),
        "total_delivered_revenue_vnd": actual_total_rev,
        "mean_daily_revenue_vnd": float(rev_series.mean()),
        "median_daily_revenue_vnd": float(rev_series.median()),
        "std_daily_revenue_vnd": float(rev_series.std(ddof=1)),
        "cv_pct": float(rev_series.std(ddof=1) / rev_series.mean() * 100.0),
        "min_daily_revenue_vnd": int(rev_series.min()),
        "max_daily_revenue_vnd": int(rev_series.max()),
        "zero_revenue_days": int((rev_series == 0).sum()),
        "order_status_counts": orders_df["order_status"].value_counts().to_dict(),
        "payment_status_counts": orders_df["payment_status"].value_counts().to_dict(),
    }


def generate_all_synthetic_data(
    config_path: Path | str = DEFAULT_CONFIG_PATH,
    output_raw_dir: Path | str | None = None,
    output_processed_dir: Path | str | None = None,
    seed_override: int | None = None,
    write_files: bool = True,
) -> dict[str, Any]:
    """Generate, validate, and optionally export all synthetic datasets."""
    cfg = load_config(config_path)
    seed = int(seed_override if seed_override is not None else cfg.get("random_seed", 42))
    start_date = str(cfg["analysis_start_date"])
    end_date = str(cfg["analysis_end_date"])
    assumptions = cfg.get("simulation_assumptions", {})
    base_orders_start = float(assumptions.get("target_orders_per_day_start", 120))
    unit_rounding = int(assumptions.get("unit_price_rounding_vnd", 1000))
    discount_rounding = int(assumptions.get("discount_rounding_vnd", 1000))
    annual_drift = float(assumptions.get("annual_price_drift_rate", 0.022))
    valid_statuses = list(cfg.get("valid_order_status", ["delivered"]))

    rng = np.random.default_rng(seed)
    dates = pd.date_range(start_date, end_date, freq="D")

    logger.info("Generating synthetic V2 data (seed=%d, %s to %s, %d days)...", seed, start_date, end_date, len(dates))
    products_df, sku_weights_by_cat = build_product_catalog(rng=rng, unit_rounding=unit_rounding)
    daily_plan = generate_daily_plan(dates=dates, rng=rng, base_orders_start=base_orders_start)
    orders_df, order_items_df = _simulate_orders_and_items(
        daily_plan=daily_plan,
        products_df=products_df,
        sku_weights_by_cat=sku_weights_by_cat,
        rng=rng,
        discount_rounding=discount_rounding,
        annual_price_drift_rate=annual_drift,
    )
    daily_df = aggregate_daily_delivered_revenue(
        orders_df=orders_df,
        order_items_df=order_items_df,
        start_date=start_date,
        end_date=end_date,
        valid_statuses=valid_statuses,
        valid_payment_statuses=["paid"],
    )

    summary = validate_synthetic_dataset(
        products_df=products_df,
        orders_df=orders_df,
        order_items_df=order_items_df,
        daily_df=daily_df,
        start_date=start_date,
        end_date=end_date,
    )

    if write_files:
        raw_dir = Path(output_raw_dir) if output_raw_dir else PROJECT_ROOT / cfg["data_paths"]["raw_dir"]
        proc_dir = (
            Path(output_processed_dir)
            if output_processed_dir
            else PROJECT_ROOT / cfg["data_paths"]["processed_dir"]
        )
        raw_dir.mkdir(parents=True, exist_ok=True)
        proc_dir.mkdir(parents=True, exist_ok=True)

        products_df.to_csv(raw_dir / "synthetic_products.csv", index=False)
        orders_df.to_csv(raw_dir / "synthetic_orders.csv", index=False)
        order_items_df.to_csv(raw_dir / "synthetic_order_items.csv", index=False)
        daily_df.to_csv(proc_dir / "daily_delivered_revenue.csv", index=False)
        logger.info("Exported synthetic CSV files to %s and %s", raw_dir, proc_dir)

    return {
        "products": products_df,
        "orders": orders_df,
        "order_items": order_items_df,
        "daily_revenue": daily_df,
        "summary": summary,
    }


def main() -> None:
    """CLI entrypoint to generate synthetic e-commerce data."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    parser = argparse.ArgumentParser(description="Generate synthetic e-commerce transaction datasets.")
    parser.add_argument("--config", type=str, default=str(DEFAULT_CONFIG_PATH), help="Path to config.json")
    args = parser.parse_args()

    result = generate_all_synthetic_data(config_path=args.config, write_files=True)
    summary = result["summary"]
    logger.info("Validation passed. Summary: %s", json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
