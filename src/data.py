"""Dataset generation (M5-schema synthetic with ground truth) and pluggable real M5 loader."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from src.config import DATA_DIR, HierarchySpec, ensure_dirs


@dataclass
class DemandDataset:
    """Canonical container for hierarchical daily retail demand data."""

    dates: pd.DatetimeIndex
    bottom_sales: pd.DataFrame          # shape (T, n_bottom), observed (contains POS outage NaNs)
    bottom_sales_clean_true: pd.DataFrame | None  # exact counterfactual sales before POS NaN injection
    all_sales: pd.DataFrame             # shape (T, n_all), aggregated using observed (NaN-propagated or imputed)
    prices: pd.DataFrame                # shape (T, n_bottom)
    promos: pd.DataFrame                # shape (T, n_bottom), binary 0/1
    calendar: pd.DataFrame              # index=dates, holiday/closure/dow/event flags
    meta: pd.DataFrame                  # index=bottom_ids (store, category, sku, regime, ...)
    hierarchy: HierarchySpec
    truth_components: pd.DataFrame | None  # ground-truth trend/seasonal/promo/arrival metadata (synthetic only)
    dataset_name: str
    is_synthetic: bool
    pos_outage_mask: pd.DataFrame       # True where day is a POS telemetry outage (missing, NOT closed store)


SKU_CATALOG: List[Dict[str, object]] = [
    # FOODS: 2 smooth, 1 seasonal, 1 promo_spiky
    {"sku": "FOODS_001", "category": "FOODS", "regime": "smooth", "base": 46.0, "price": 3.49, "trend_pct": 0.14, "weekly_amp": 0.22, "annual_amp": 0.10, "annual_phase": 0.2},
    {"sku": "FOODS_002", "category": "FOODS", "regime": "smooth", "base": 34.0, "price": 4.99, "trend_pct": 0.08, "weekly_amp": 0.18, "annual_amp": 0.08, "annual_phase": -0.6},
    {"sku": "FOODS_003", "category": "FOODS", "regime": "seasonal", "base": 24.0, "price": 6.49, "trend_pct": 0.10, "weekly_amp": 0.20, "annual_amp": 0.48, "annual_phase": -1.3},
    {"sku": "FOODS_004", "category": "FOODS", "regime": "promo_spiky", "base": 22.0, "price": 7.99, "trend_pct": 0.06, "weekly_amp": 0.24, "annual_amp": 0.14, "annual_phase": 0.4},
    # HOUSEHOLD: 1 smooth, 1 seasonal, 1 promo_spiky, 1 intermittent
    {"sku": "HOUSEHOLD_001", "category": "HOUSEHOLD", "regime": "smooth", "base": 20.0, "price": 9.99, "trend_pct": 0.11, "weekly_amp": 0.16, "annual_amp": 0.09, "annual_phase": 0.8},
    {"sku": "HOUSEHOLD_002", "category": "HOUSEHOLD", "regime": "seasonal", "base": 15.0, "price": 14.99, "trend_pct": 0.07, "weekly_amp": 0.18, "annual_amp": 0.45, "annual_phase": 1.1},
    {"sku": "HOUSEHOLD_003", "category": "HOUSEHOLD", "regime": "promo_spiky", "base": 14.0, "price": 19.49, "trend_pct": 0.05, "weekly_amp": 0.21, "annual_amp": 0.15, "annual_phase": -0.3},
    {"sku": "HOUSEHOLD_004", "category": "HOUSEHOLD", "regime": "intermittent", "base": 3.4, "price": 24.99, "p_arrive": 0.21, "obsolescence_rate": 0.00025},
    # HOBBIES: 1 seasonal, 1 promo_spiky, 2 intermittent
    {"sku": "HOBBIES_001", "category": "HOBBIES", "regime": "seasonal", "base": 12.0, "price": 18.99, "trend_pct": 0.12, "weekly_amp": 0.28, "annual_amp": 0.52, "annual_phase": 0.0},
    {"sku": "HOBBIES_002", "category": "HOBBIES", "regime": "promo_spiky", "base": 10.5, "price": 27.99, "trend_pct": 0.09, "weekly_amp": 0.25, "annual_amp": 0.18, "annual_phase": -0.5},
    {"sku": "HOBBIES_003", "category": "HOBBIES", "regime": "intermittent", "base": 2.6, "price": 32.99, "p_arrive": 0.14, "obsolescence_rate": 0.0000},
    {"sku": "HOBBIES_004", "category": "HOBBIES", "regime": "intermittent", "base": 2.0, "price": 39.99, "p_arrive": 0.09, "obsolescence_rate": 0.00045},
]

STORE_MULTS = {"CA_1": 1.18, "CA_2": 0.90, "TX_1": 1.02}


def build_hierarchy(meta: pd.DataFrame) -> HierarchySpec:
    """Construct exact summing matrix S for Total -> Store -> Category -> Store x Category -> SKU x Store."""
    bottom_ids = list(meta.index)
    stores = sorted(meta["store"].unique())
    categories = sorted(meta["category"].unique())
    store_cats = [f"{s}__{c}" for s in stores for c in categories]

    levels = {
        "total": ["TOTAL"],
        "store": stores,
        "category": categories,
        "store_category": store_cats,
        "sku_store": bottom_ids,
    }
    all_ids: List[str] = []
    node_to_level: Dict[str, str] = {}
    for lvl, ids in levels.items():
        all_ids.extend(ids)
        for nid in ids:
            node_to_level[nid] = lvl

    S = np.zeros((len(all_ids), len(bottom_ids)), dtype=float)
    col_map = {bid: j for j, bid in enumerate(bottom_ids)}
    row_map = {nid: i for i, nid in enumerate(all_ids)}

    for bid in bottom_ids:
        j = col_map[bid]
        s = meta.loc[bid, "store"]
        c = meta.loc[bid, "category"]
        S[row_map["TOTAL"], j] = 1.0
        S[row_map[s], j] = 1.0
        S[row_map[c], j] = 1.0
        S[row_map[f"{s}__{c}"], j] = 1.0
        S[row_map[bid], j] = 1.0

    return HierarchySpec(
        all_ids=all_ids,
        bottom_ids=bottom_ids,
        levels=levels,
        node_to_level=node_to_level,
        S=S,
    )


def _us_retail_calendar(dates: pd.DatetimeIndex) -> pd.DataFrame:
    """Create rich retail calendar with holidays, store closures, SNAP-like payday effects."""
    df = pd.DataFrame(index=dates)
    df.index.name = "date"
    df["dow"] = dates.dayofweek  # 0=Mon .. 6=Sun
    df["is_weekend"] = (df["dow"] >= 5).astype(int)
    df["day_of_month"] = dates.day
    df["month"] = dates.month
    df["day_of_year"] = dates.dayofyear

    # Exact Christmas Day closure (like M5)
    df["is_closed"] = ((dates.month == 12) & (dates.day == 25)).astype(int)

    # Major demand-shifting US holidays / retail peaks
    is_new_year = (dates.month == 1) & (dates.day == 1)
    is_july4 = (dates.month == 7) & (dates.day == 4)
    is_halloween = (dates.month == 10) & (dates.day == 31)
    is_pre_xmas = (dates.month == 12) & (dates.day >= 18) & (dates.day <= 24)
    is_post_xmas = (dates.month == 12) & (dates.day >= 26) & (dates.day <= 28)

    # Thanksgiving = 4th Thursday of November; Black Friday = day after
    is_thanksgiving = np.zeros(len(dates), dtype=bool)
    is_black_friday = np.zeros(len(dates), dtype=bool)
    is_memorial = np.zeros(len(dates), dtype=bool)
    for yr in dates.year.unique():
        nov_thurs = dates[(dates.year == yr) & (dates.month == 11) & (dates.dayofweek == 3)]
        if len(nov_thurs) >= 4:
            tg = nov_thurs[3]
            is_thanksgiving |= (dates == tg)
            is_black_friday |= (dates == tg + pd.Timedelta(days=1))
        may_mons = dates[(dates.year == yr) & (dates.month == 5) & (dates.dayofweek == 0)]
        if len(may_mons) >= 1:
            is_memorial |= (dates == may_mons[-1])

    df["is_holiday"] = (
        is_new_year | is_july4 | is_halloween | is_thanksgiving | is_black_friday | is_memorial | is_pre_xmas
    ).astype(int)
    df["is_black_friday"] = is_black_friday.astype(int)
    df["is_pre_xmas"] = is_pre_xmas.astype(int)
    df["is_post_xmas"] = is_post_xmas.astype(int)
    df["is_payday"] = ((dates.day <= 3) | ((dates.day >= 15) & (dates.day <= 16))).astype(int)

    # Explicit holiday demand multiplier profile (Christmas closure overrides to 0)
    event_name = np.full(len(dates), "none", dtype=object)
    event_name[is_new_year] = "NewYear"
    event_name[is_memorial] = "MemorialDay"
    event_name[is_july4] = "July4th"
    event_name[is_halloween] = "Halloween"
    event_name[is_thanksgiving] = "Thanksgiving"
    event_name[is_black_friday] = "BlackFriday"
    event_name[is_pre_xmas] = "PreChristmas"
    event_name[df["is_closed"] == 1] = "ChristmasClosed"
    df["event_name"] = event_name
    return df


def aggregate_hierarchy(bottom_df: pd.DataFrame, hierarchy: HierarchySpec, min_count: int = 1) -> pd.DataFrame:
    """Aggregate bottom-level matrix to all hierarchy levels via S summing matrix."""
    arr = bottom_df.to_numpy(dtype=float)
    # Propagate NaNs cleanly: sum ignoring NaN only if at least one observed, else NaN
    nan_mask = np.isnan(arr)
    filled = np.where(nan_mask, 0.0, arr)
    all_vals = filled @ hierarchy.S.T
    if nan_mask.any():
        obs_counts = (~nan_mask).astype(float) @ hierarchy.S.T
        all_vals = np.where(obs_counts >= min_count, all_vals, np.nan)
    return pd.DataFrame(all_vals, index=bottom_df.index, columns=hierarchy.all_ids)


def generate_synthetic_m5(
    start_date: str = "2022-01-01",
    n_days: int = 1096,
    seed: int = 42,
) -> DemandDataset:
    """Generate realistic M5-schema hierarchical retail demand with ground-truth components.

    Design includes:
    - 3 stores x 3 categories x 4 SKUs/cat = 36 bottom series (52 total hierarchy nodes)
    - 4 demand regimes: smooth, seasonal, promo_spiky (with pantry-loading dip!), intermittent (Croston/TSB)
    - Annual Fourier + weekly seasonality + holiday peaks + Christmas closures (sales=0)
    - Distinct POS outage NaN windows (for Kalman smoothing recovery evaluation!)
    - Dynamic prices + promotions + rare flash-sale outliers
    """
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start=start_date, periods=n_days, freq="D")
    calendar = _us_retail_calendar(dates)
    t = np.arange(n_days, dtype=float)
    dow_pattern = np.array([-0.14, -0.10, -0.06, 0.00, 0.16, 0.28, 0.22])  # Mon..Sun retail curve

    meta_rows = []
    sales_clean_dict: Dict[str, np.ndarray] = {}
    sales_obs_dict: Dict[str, np.ndarray] = {}
    prices_dict: Dict[str, np.ndarray] = {}
    promos_dict: Dict[str, np.ndarray] = {}
    outage_dict: Dict[str, np.ndarray] = {}
    truth_rows = []

    # Define deterministic POS outage blocks per store (store telemetry lost, NOT closed)
    store_outages: Dict[str, List[Tuple[int, int]]] = {
        "CA_1": [(215, 217), (612, 613)],
        "CA_2": [(340, 342), (790, 791)],
        "TX_1": [(465, 467), (855, 856)],
    }

    for store, s_mult in STORE_MULTS.items():
        # Store-specific slight annual phase and growth variance
        s_growth_adj = rng.normal(0.0, 0.025)
        for spec in SKU_CATALOG:
            sku = str(spec["sku"])
            cat = str(spec["category"])
            regime = str(spec["regime"])
            series_id = f"{sku}__{store}"
            base_price = float(spec["price"]) * rng.uniform(0.96, 1.04)

            # Price trajectory with occasional minor price steps
            price = np.full(n_days, base_price)
            for step_day in [int(0.22 * n_days), int(0.51 * n_days), int(0.77 * n_days)]:
                if 0 < step_day < n_days:
                    price[step_day:] *= rng.uniform(0.97, 1.05)

            # Promotional calendar (clustered 3-5 day campaigns + Black Friday)
            promo = np.zeros(n_days, dtype=int)
            if regime == "promo_spiky":
                n_campaigns = 20
                dur_range = (4, 7)
                discount_range = (0.18, 0.30)
            elif regime in ("smooth", "seasonal"):
                n_campaigns = 8
                dur_range = (3, 5)
                discount_range = (0.10, 0.18)
            else:
                n_campaigns = 3
                dur_range = (2, 4)
                discount_range = (0.10, 0.15)

            campaign_starts = rng.choice(np.arange(14, n_days - 14), size=n_campaigns, replace=False)
            for cs in campaign_starts:
                dur = int(rng.integers(dur_range[0], dur_range[1] + 1))
                promo[cs : min(cs + dur, n_days)] = 1
            if regime in ("promo_spiky", "seasonal"):
                promo[calendar["is_black_friday"].to_numpy() == 1] = 1
            promo[calendar["is_closed"].to_numpy() == 1] = 0

            discounts = np.where(
                promo == 1,
                rng.uniform(discount_range[0], discount_range[1], size=n_days),
                0.0,
            )
            eff_price = np.round(price * (1.0 - discounts), 2)

            # Post-promo pantry-loading dip (days immediately after promo ends)
            prev_promo = np.roll(promo, 1)
            prev_promo[0] = 0
            post_promo_1 = (promo == 0) & (prev_promo == 1)
            prev_promo2 = np.roll(promo, 2)
            prev_promo2[:2] = 0
            post_promo_2 = (promo == 0) & (prev_promo == 0) & (prev_promo2 == 1)

            holiday_mult = np.ones(n_days)
            holiday_mult += 0.35 * calendar["is_black_friday"].to_numpy()
            holiday_mult += 0.25 * calendar["is_pre_xmas"].to_numpy()
            holiday_mult += 0.10 * calendar["is_holiday"].to_numpy()
            holiday_mult -= 0.16 * calendar["is_post_xmas"].to_numpy()
            holiday_mult += 0.06 * calendar["is_payday"].to_numpy()

            if regime != "intermittent":
                base = float(spec["base"]) * s_mult * rng.uniform(0.92, 1.08)
                trend_pct = float(spec["trend_pct"]) + s_growth_adj
                weekly_amp = float(spec["weekly_amp"])
                annual_amp = float(spec["annual_amp"])
                annual_phase = float(spec["annual_phase"]) + rng.normal(0.0, 0.12)

                # Multiplicative structural component
                trend_factor = 1.0 + trend_pct * (t / n_days)
                weekly_factor = 1.0 + weekly_amp * dow_pattern[calendar["dow"].to_numpy()] / 0.28
                annual_factor = 1.0 + annual_amp * (
                    0.78 * np.sin(2.0 * np.pi * t / 365.25 + annual_phase)
                    + 0.22 * np.cos(4.0 * np.pi * t / 365.25 - annual_phase * 0.5)
                )
                # Ensure strictly positive structural curve
                annual_factor = np.clip(annual_factor, 0.35, 2.2)

                if regime == "promo_spiky":
                    promo_lift = 1.0 + 0.95 * promo - 0.24 * post_promo_1 - 0.10 * post_promo_2
                    # Inject 2 flash-sale promo outliers in training region (audited in Stage 2)
                    lo_fd = min(100, max(14, n_days // 5))
                    hi_fd = max(lo_fd + 10, min(950, n_days - 60))
                    flash_days = rng.choice(np.arange(lo_fd, hi_fd), size=2, replace=False)
                    for fd in flash_days:
                        promo[fd] = 1
                        promo_lift[fd] = 2.85
                        eff_price[fd] = np.round(price[fd] * 0.65, 2)
                else:
                    promo_lift = 1.0 + 0.30 * promo - 0.06 * post_promo_1

                # Mild AR(1) autocorrelated latent demand shock (realistic for classical/state-space recovery!)
                eps = rng.normal(0.0, 0.075 if regime == "smooth" else 0.095, size=n_days)
                ar_shock = np.zeros(n_days)
                phi_true = 0.35 if regime == "smooth" else 0.25
                for idx in range(1, n_days):
                    ar_shock[idx] = phi_true * ar_shock[idx - 1] + eps[idx]

                mu = base * trend_factor * weekly_factor * annual_factor * holiday_mult * promo_lift * np.exp(ar_shock)
                mu = np.clip(mu, 0.2, None)
                mu_true_clean = base * trend_factor * weekly_factor * annual_factor * holiday_mult * promo_lift
                mu_true_clean[calendar["is_closed"].to_numpy() == 1] = 0.0

                # Negative Binomial overdispersed counts (retail sales have variance > mean)
                disp_r = 24.0 if regime == "smooth" else (16.0 if regime == "seasonal" else 10.0)
                p_nb = disp_r / (disp_r + mu)
                y_clean = rng.negative_binomial(disp_r, p_nb).astype(float)
                y_clean[calendar["is_closed"].to_numpy() == 1] = 0.0

                true_p_arrive = 1.0
                true_mean_size = float(np.mean(mu_true_clean[calendar["is_closed"].to_numpy() == 0]))
            else:
                # Genuine Croston/SBA/TSB intermittent regime
                p0 = float(spec["p_arrive"]) * rng.uniform(0.88, 1.15)
                obs_rate = float(spec["obsolescence_rate"])
                size_mean = float(spec["base"]) * (0.92 + 0.14 * s_mult)
                # Slight weekend bump & promo bump in arrival probability
                p_t = p0 * np.exp(-obs_rate * t) * (1.0 + 0.20 * calendar["is_weekend"].to_numpy() + 0.45 * promo)
                p_t = np.clip(p_t, 0.02, 0.65)
                p_t[calendar["is_closed"].to_numpy() == 1] = 0.0

                arrivals = rng.binomial(1, p_t)
                # Shifted Poisson / overdispersed positive order size (size >= 1)
                sizes = 1 + rng.negative_binomial(3.5, 3.5 / (3.5 + max(size_mean - 1.0, 0.5)), size=n_days)
                y_clean = (arrivals * sizes).astype(float)
                y_clean[calendar["is_closed"].to_numpy() == 1] = 0.0
                mu_true_clean = p_t * (1.0 + max(size_mean - 1.0, 0.5))
                true_p_arrive = float(np.mean(p_t[calendar["is_closed"].to_numpy() == 0]))
                true_mean_size = float(size_mean)

            # Inject store-level POS telemetry outages (NaN in observed, preserved in clean_true)
            outage_mask = np.zeros(n_days, dtype=bool)
            for a, b in store_outages[store]:
                if a < n_days:
                    outage_mask[a : min(b, n_days)] = True
            y_obs = y_clean.copy()
            y_obs[outage_mask] = np.nan

            sales_clean_dict[series_id] = y_clean
            sales_obs_dict[series_id] = y_obs
            prices_dict[series_id] = eff_price
            promos_dict[series_id] = promo.astype(float)
            outage_dict[series_id] = outage_mask

            nonzero_clean = y_clean[calendar["is_closed"].to_numpy() == 0]
            meta_rows.append({
                "series_id": series_id,
                "sku": sku,
                "store": store,
                "category": cat,
                "regime": regime,
                "base_price": round(base_price, 2),
                "true_p_arrive": round(true_p_arrive, 4),
                "true_mean_size": round(true_mean_size, 3),
                "zero_rate": round(float(np.mean(nonzero_clean == 0)), 4),
                "mean_sales": round(float(np.mean(nonzero_clean)), 3),
            })

            # Save concise summary row of ground truth for final 28-day recovery verification
            truth_rows.append({
                "series_id": series_id,
                "regime": regime,
                "true_mean_last28": round(float(np.mean(mu_true_clean[-28:])), 4),
                "true_trend_pct": round(float(spec.get("trend_pct", 0.0)), 4),
                "true_annual_amp": round(float(spec.get("annual_amp", 0.0)), 4),
                "true_weekly_amp": round(float(spec.get("weekly_amp", 0.0)), 4),
                "true_p_arrive": round(true_p_arrive, 4),
            })

    meta = pd.DataFrame(meta_rows).set_index("series_id")
    hierarchy = build_hierarchy(meta)
    bottom_sales = pd.DataFrame(sales_obs_dict, index=dates)[hierarchy.bottom_ids]
    bottom_sales_clean = pd.DataFrame(sales_clean_dict, index=dates)[hierarchy.bottom_ids]
    prices = pd.DataFrame(prices_dict, index=dates)[hierarchy.bottom_ids]
    promos = pd.DataFrame(promos_dict, index=dates)[hierarchy.bottom_ids]
    pos_outage_mask = pd.DataFrame(outage_dict, index=dates)[hierarchy.bottom_ids]
    all_sales = aggregate_hierarchy(bottom_sales, hierarchy, min_count=1)
    truth_df = pd.DataFrame(truth_rows).set_index("series_id")

    return DemandDataset(
        dates=dates,
        bottom_sales=bottom_sales,
        bottom_sales_clean_true=bottom_sales_clean,
        all_sales=all_sales,
        prices=prices,
        promos=promos,
        calendar=calendar,
        meta=meta,
        hierarchy=hierarchy,
        truth_components=truth_df,
        dataset_name="synthetic_m5_hierarchy_v1",
        is_synthetic=True,
        pos_outage_mask=pos_outage_mask,
    )


def load_m5_subset(
    data_dir: Path,
    stores: List[str] | None = None,
    n_skus_per_cat: int = 4,
    start_day: int = 845,
) -> DemandDataset:
    """Load real Kaggle/Zenodo M5 Walmart CSV files (CC BY 4.0, DOI 10.5281/zenodo.12636070).

    Expects `sales_train_evaluation.csv`, `calendar.csv`, and `sell_prices.csv` in `data_dir`.
    SKU selection uses strictly training-window statistics (first 700 days of the slice) to avoid
    any validation/test selection leakage, spanning smooth staples, seasonal/price-reactive items,
    and genuinely intermittent Croston/TSB SKUs across all selected stores.
    """
    sales_path = data_dir / "sales_train_evaluation.csv"
    cal_path = data_dir / "calendar.csv"
    price_path = data_dir / "sell_prices.csv"
    for p in (sales_path, cal_path, price_path):
        if not p.exists():
            raise FileNotFoundError(
                f"Real M5 file missing: {p}. Download CC BY 4.0 archive from "
                f"https://zenodo.org/records/12636070 or set dataset.mode='synthetic' in configs/config.yaml."
            )

    sales_raw = pd.read_csv(sales_path)
    cal_raw = pd.read_csv(cal_path)

    stores = stores or ["CA_1", "CA_2", "TX_1"]
    sales_raw = sales_raw[sales_raw["store_id"].isin(stores)].copy()
    d_cols = [c for c in sales_raw.columns if c.startswith("d_")][start_day:]
    train_select_cols = d_cols[: min(700, len(d_cols) - 100)]

    # Keep only SKUs active in ALL requested stores during early training (no cold-start dead rows)
    active_tr = sales_raw[train_select_cols[:200]].sum(axis=1) > 0
    late_tr = sales_raw[train_select_cols[-200:]].sum(axis=1) > 0
    sales_act = sales_raw[active_tr & late_tr].copy()

    # Load prices only for candidate active items in selected stores via filtered chunks
    cal_sub = cal_raw[cal_raw["d"].isin(d_cols)].copy()
    wm_wks = set(cal_sub["wm_yr_wk"].unique())
    store_set = set(stores)

    chosen_items: List[str] = []
    for cat, grp in sales_act.groupby("cat_id"):
        # Require presence in every selected store
        cnt = grp.groupby("item_id")["store_id"].nunique()
        valid = cnt[cnt == len(stores)].index
        cgrp = grp[grp["item_id"].isin(valid)]
        item_zr = cgrp.groupby("item_id")[train_select_cols].apply(lambda x: (x.to_numpy() == 0).mean())
        item_mean = cgrp.groupby("item_id")[train_select_cols].apply(lambda x: x.to_numpy().mean())

        # Stratified deterministic picks per category spanning smooth -> mid/promo -> intermittent
        smooth_pool = item_zr[item_zr < 0.25].sort_values(ascending=True)
        # Prefer high-volume staples inside smooth/mid pools
        picks: List[str] = []
        if len(smooth_pool) > 0:
            top_vol = item_mean.loc[smooth_pool.index].sort_values(ascending=False)
            picks.append(str(top_vol.index[0]))
            if n_skus_per_cat >= 4 and len(top_vol) >= 3:
                picks.append(str(top_vol.index[2]))

        mid_pool = item_zr[(item_zr >= 0.20) & (item_zr < 0.55)]
        if len(mid_pool) > 0:
            mid_vol = item_mean.loc[[i for i in mid_pool.index if i not in picks]].sort_values(ascending=False)
            if len(mid_vol) > 0:
                picks.append(str(mid_vol.index[0]))

        inter_pool = item_zr[(item_zr >= 0.62) & (item_zr <= 0.86)]
        if len(inter_pool) > 0:
            inter_vol = item_mean.loc[[i for i in inter_pool.index if i not in picks]].sort_values(ascending=False)
            if len(inter_vol) > 0:
                picks.append(str(inter_vol.index[0]))

        # Fill any remainder deterministically across zero-rate quantiles
        if len(picks) < n_skus_per_cat:
            rem = item_zr.drop(labels=picks, errors="ignore").sort_values()
            need = n_skus_per_cat - len(picks)
            idxs = np.linspace(0, len(rem) - 1, need, dtype=int)
            picks.extend([str(rem.index[k]) for k in idxs])

        chosen_items.extend(picks[:n_skus_per_cat])

    sub = sales_act[sales_act["item_id"].isin(chosen_items)].copy()
    sub["series_id"] = sub["item_id"] + "__" + sub["store_id"]
    sub = sub.sort_values(["store_id", "cat_id", "item_id"]).reset_index(drop=True)

    # Efficient chunked read of sell_prices.csv (~194 MB -> <2s)
    chosen_set = set(chosen_items)
    price_chunks = []
    for chunk in pd.read_csv(price_path, chunksize=250_000):
        m = chunk["store_id"].isin(store_set) & chunk["item_id"].isin(chosen_set) & chunk["wm_yr_wk"].isin(wm_wks)
        if m.any():
            price_chunks.append(chunk.loc[m])
    price_merge = pd.concat(price_chunks, ignore_index=True)
    price_pivot = price_merge.pivot_table(index="wm_yr_wk", columns=["item_id", "store_id"], values="sell_price")

    dates = pd.DatetimeIndex(pd.to_datetime(cal_sub["date"]))
    calendar = pd.DataFrame(index=dates)
    calendar.index.name = "date"
    calendar["dow"] = dates.dayofweek
    calendar["is_weekend"] = (calendar["dow"] >= 5).astype(int)
    calendar["day_of_month"] = dates.day
    calendar["month"] = dates.month
    calendar["day_of_year"] = dates.dayofyear
    calendar["is_closed"] = ((dates.month == 12) & (dates.day == 25)).astype(int)
    calendar["is_holiday"] = cal_sub["event_name_1"].notna().astype(int).to_numpy()
    calendar["is_national_event"] = (cal_sub["event_type_1"] == "National").astype(int).to_numpy()
    calendar["is_cultural_event"] = (cal_sub["event_type_1"] == "Cultural").astype(int).to_numpy()
    calendar["is_sporting_event"] = (cal_sub["event_type_1"] == "Sporting").astype(int).to_numpy()
    calendar["is_religious_event"] = (cal_sub["event_type_1"] == "Religious").astype(int).to_numpy()
    calendar["is_black_friday"] = 0  # M5 does not label Black Friday explicitly; keep schema compatible
    calendar["is_pre_xmas"] = ((dates.month == 12) & (dates.day >= 18) & (dates.day <= 24)).astype(int)
    calendar["is_post_xmas"] = ((dates.month == 12) & (dates.day >= 26) & (dates.day <= 28)).astype(int)
    calendar["is_payday"] = ((dates.day <= 3) | ((dates.day >= 15) & (dates.day <= 16))).astype(int)
    calendar["snap_CA"] = cal_sub["snap_CA"].to_numpy(dtype=int)
    calendar["snap_TX"] = cal_sub["snap_TX"].to_numpy(dtype=int)
    calendar["snap_WI"] = cal_sub["snap_WI"].to_numpy(dtype=int)
    calendar["event_name"] = cal_sub["event_name_1"].fillna("none").to_numpy()

    bottom_sales = pd.DataFrame(
        sub[d_cols].to_numpy(dtype=float).T,
        index=dates,
        columns=sub["series_id"].tolist(),
    )

    prices_dict = {}
    for _, row in sub.iterrows():
        sid = row["series_id"]
        key = (row["item_id"], row["store_id"])
        if key in price_pivot.columns:
            p_wk = cal_sub["wm_yr_wk"].map(price_pivot[key]).ffill().bfill().to_numpy(dtype=float)
        else:
            p_wk = np.full(len(dates), 5.0)
        prices_dict[sid] = p_wk
    prices = pd.DataFrame(prices_dict, index=dates)[bottom_sales.columns]

    # Infer promo proxy from temporary price drops >= 4% below causal 56d rolling median (strictly backward!)
    rolling_med = prices.rolling(56, min_periods=7).median().bfill()
    promos = (prices < 0.96 * rolling_med).astype(float)

    # Compute train-only descriptive profile label for visualization/stratification (not ground truth!)
    tr_sales = bottom_sales.iloc[: len(train_select_cols)]
    is_cl_tr = calendar["is_closed"].iloc[: len(train_select_cols)].to_numpy() == 1
    meta_rows = []
    for _, row in sub.iterrows():
        sid = row["series_id"]
        y_open_tr = tr_sales[sid].to_numpy(dtype=float)[~is_cl_tr]
        zr = float(np.mean(y_open_tr == 0))
        if zr >= 0.45:
            regime = "intermittent"
        elif float(promos[sid].iloc[: len(train_select_cols)].mean()) >= 0.04:
            regime = "promo_spiky"
        else:
            # Measure annual seasonality strength strictly on training slice
            t_op = np.arange(len(y_open_tr), dtype=float)
            ly = np.log1p(np.clip(y_open_tr, 0.0, None))
            X_a = np.column_stack([np.ones_like(t_op), np.sin(2 * np.pi * t_op / 365.25), np.cos(2 * np.pi * t_op / 365.25)])
            b, *_ = np.linalg.lstsq(X_a, ly, rcond=None)
            r2 = 1.0 - float(np.sum((ly - X_a @ b) ** 2)) / (float(np.sum((ly - ly.mean()) ** 2)) + 1e-9)
            regime = "seasonal" if r2 >= 0.14 else "smooth"
        meta_rows.append({
            "series_id": sid,
            "sku": row["item_id"],
            "store": row["store_id"],
            "category": row["cat_id"],
            "dept_id": row["dept_id"],
            "regime": regime,
            "base_price": round(float(prices[sid].iloc[: len(train_select_cols)].median()), 2),
            "true_p_arrive": np.nan,
            "true_mean_size": np.nan,
            "zero_rate": round(float((bottom_sales[sid].to_numpy()[calendar["is_closed"].to_numpy() == 0] == 0).mean()), 4),
            "mean_sales": round(float(bottom_sales[sid].mean()), 3),
        })
    meta = pd.DataFrame(meta_rows).set_index("series_id")
    hierarchy = build_hierarchy(meta)
    bottom_sales = bottom_sales[hierarchy.bottom_ids]
    prices = prices[hierarchy.bottom_ids]
    promos = promos[hierarchy.bottom_ids]
    all_sales = aggregate_hierarchy(bottom_sales, hierarchy, min_count=1)
    pos_outage_mask = bottom_sales.isna()

    return DemandDataset(
        dates=dates,
        bottom_sales=bottom_sales,
        bottom_sales_clean_true=None,
        all_sales=all_sales,
        prices=prices,
        promos=promos,
        calendar=calendar,
        meta=meta,
        hierarchy=hierarchy,
        truth_components=None,
        dataset_name="m5_walmart_real_cc_by_4",
        is_synthetic=False,
        pos_outage_mask=pos_outage_mask,
    )


def save_dataset(ds: DemandDataset, out_dir: Path | None = None) -> None:
    """Persist dataset tables under artifacts/data/."""
    ensure_dirs()
    target = out_dir or DATA_DIR
    target.mkdir(parents=True, exist_ok=True)
    ds.bottom_sales.to_parquet(target / "bottom_sales.parquet")
    ds.all_sales.to_parquet(target / "all_sales.parquet")
    ds.prices.to_parquet(target / "prices.parquet")
    ds.promos.to_parquet(target / "promos.parquet")
    ds.calendar.to_parquet(target / "calendar.parquet")
    ds.meta.to_parquet(target / "meta.parquet")
    ds.pos_outage_mask.to_parquet(target / "pos_outage_mask.parquet")
    if ds.bottom_sales_clean_true is not None:
        ds.bottom_sales_clean_true.to_parquet(target / "bottom_sales_clean_true.parquet")
    if ds.truth_components is not None:
        ds.truth_components.to_parquet(target / "truth_components.parquet")


def load_dataset(cfg: Dict) -> DemandDataset:
    """Load configured dataset (real Walmart M5 CSVs or synthetic M5-schema fallback)."""
    ds_cfg = cfg["dataset"]
    if ds_cfg["mode"] == "m5":
        return load_m5_subset(
            Path(ds_cfg["m5_data_dir"]),
            stores=ds_cfg.get("stores"),
            n_skus_per_cat=int(ds_cfg.get("n_skus_per_cat", 4)),
            start_day=int(ds_cfg.get("m5_start_day", 845)),
        )
    return generate_synthetic_m5(
        start_date=ds_cfg["start_date"],
        n_days=int(ds_cfg["n_days"]),
        seed=int(cfg["seed"]),
    )
