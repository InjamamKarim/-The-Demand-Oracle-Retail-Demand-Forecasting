"""Stage 4: Leakage-free preprocessing, Kalman imputation, train-only Fourier features, and SKU demand clustering."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple
import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.structural import UnobservedComponents

from src.audit import syntetos_boylan_stats
from src.data import DemandDataset


def kalman_impute_series(y: pd.Series, is_closed: np.ndarray) -> Tuple[pd.Series, int]:
    """Impute missing POS outage observations via Kalman smoothing (UnobservedComponents).

    Scheduled store closures (is_closed==1) are explicitly held at 0.0 and never imputed.
    """
    arr = y.to_numpy(dtype=float).copy()
    missing_mask = np.isnan(arr) & (is_closed == 0)
    n_imputed = int(missing_mask.sum())
    if n_imputed == 0:
        arr[is_closed == 1] = 0.0
        return pd.Series(arr, index=y.index, name=y.name), 0

    arr_for_kf = arr.copy()
    # Keep closed days masked during Kalman smoothing so zero closures don't drag down level
    arr_for_kf[is_closed == 1] = np.nan
    try:
        mod = UnobservedComponents(
            arr_for_kf,
            level="local level",
            seasonal=7,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = mod.fit(disp=False, maxiter=80)
        smoothed = res.smoothed_state[0]
        # Prefer predicted observation (level + seasonal) from Kalman smoother
        fitted = res.fittedvalues
        # Wait: fittedvalues is filtered one-step; use predict() which incorporates smoothed state!
        in_sample_pred = res.filter_results.forecasts[0]
        # Better yet, reconstruct smoothed observation directly: level + seasonal (state 0 + state 1)
        if res.smoothed_state.shape[0] >= 2:
            obs_hat = res.smoothed_state[0] + res.smoothed_state[1]
        else:
            obs_hat = smoothed
        obs_hat = np.where(np.isfinite(obs_hat), obs_hat, in_sample_pred)
        arr[missing_mask] = np.clip(np.round(obs_hat[missing_mask]), 0.0, None)
    except Exception:
        # Graceful deterministic fallback: linear interpolation on observed open days
        tmp = pd.Series(arr_for_kf, index=y.index).interpolate(method="time").bfill().ffill()
        arr[missing_mask] = np.clip(np.round(tmp.to_numpy()[missing_mask]), 0.0, None)

    arr[is_closed == 1] = 0.0
    return pd.Series(arr, index=y.index, name=y.name), n_imputed


def make_fourier_terms(
    dates: pd.DatetimeIndex,
    origin_date: pd.Timestamp,
    period: float = 365.25,
    order: int = 3,
) -> pd.DataFrame:
    """Build annual Fourier sin/cos basis anchored strictly to train origin_date."""
    t = (dates - origin_date).days.to_numpy(dtype=float)
    cols: Dict[str, np.ndarray] = {}
    for k in range(1, order + 1):
        angle = 2.0 * np.pi * k * t / period
        cols[f"sin_{k}"] = np.sin(angle)
        cols[f"cos_{k}"] = np.cos(angle)
    return pd.DataFrame(cols, index=dates)


def build_exog_matrix(
    dates: pd.DatetimeIndex,
    calendar: pd.DataFrame,
    promo: pd.Series,
    price: pd.Series,
    origin_date: pd.Timestamp,
    price_mean: float,
    price_std: float,
    fourier_order: int = 3,
    include_fourier: bool = True,
    store_code: str | None = None,
) -> pd.DataFrame:
    """Construct exogenous regressor matrix aligned strictly to `dates` using train-fitted statistics."""
    cal = calendar.loc[dates]
    p_arr = promo.loc[dates].to_numpy(dtype=float)
    prev_p = np.roll(p_arr, 1)
    prev_p[0] = 0.0
    post_promo_1 = ((p_arr == 0) & (prev_p == 1)).astype(float)

    price_z = np.clip((price.loc[dates].to_numpy(dtype=float) - price_mean) / max(price_std, 1e-6), -3.5, 3.5)
    exog_dict = {
        "promo": p_arr,
        "post_promo_1": post_promo_1,
        "price_z": price_z,
        "is_black_friday": cal["is_black_friday"].to_numpy(dtype=float),
        "is_pre_xmas": cal["is_pre_xmas"].to_numpy(dtype=float),
        "is_post_xmas": cal["is_post_xmas"].to_numpy(dtype=float),
        "is_holiday": cal["is_holiday"].to_numpy(dtype=float),
        "is_payday": cal["is_payday"].to_numpy(dtype=float),
        "is_closed": cal["is_closed"].to_numpy(dtype=float),
    }
    # Deterministic day-of-week dummies (prevents Sunday/Friday spikes from tricking local-level Kalman gain!)
    dow_arr = cal["dow"].to_numpy(dtype=int)
    for d_i in range(6):  # Mon..Sat vs Sun reference
        exog_dict[f"dow_{d_i}"] = (dow_arr == d_i).astype(float)
    # Add real M5 state-specific SNAP food-stamp indicator when present
    if store_code is not None:
        state = store_code.split("_")[0]
        snap_col = f"snap_{state}"
        if snap_col in cal.columns:
            exog_dict["snap_active"] = cal[snap_col].to_numpy(dtype=float)
    elif "snap_CA" in cal.columns and "snap_TX" in cal.columns:
        exog_dict["snap_active"] = 0.5 * (cal["snap_CA"].to_numpy(dtype=float) + cal["snap_TX"].to_numpy(dtype=float))
    if "is_national_event" in cal.columns:
        exog_dict["is_national_event"] = cal["is_national_event"].to_numpy(dtype=float)
        exog_dict["is_cultural_event"] = cal["is_cultural_event"].to_numpy(dtype=float)
        exog_dict["is_sporting_event"] = cal["is_sporting_event"].to_numpy(dtype=float)
    exog = pd.DataFrame(exog_dict, index=dates)
    if include_fourier:
        fourier = make_fourier_terms(dates, origin_date=origin_date, period=365.25, order=fourier_order)
        exog = pd.concat([exog, fourier], axis=1)
    return exog


@dataclass
class TrainOnlyPreprocessor:
    """Stateful preprocessor fit strictly on the training window to guarantee zero leakage."""

    fourier_order: int = 3
    origin_date_: pd.Timestamp | None = None
    price_means_: Dict[str, float] | None = None
    price_stds_: Dict[str, float] | None = None
    clusters_: Dict[str, str] | None = None
    imputed_counts_: Dict[str, int] | None = None

    def fit_transform_bottom(
        self,
        bottom_sales: pd.DataFrame,
        prices: pd.DataFrame,
        promos: pd.DataFrame,
        calendar: pd.DataFrame,
        train_end_idx: int,
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Fit imputation, scalers, Fourier origin, and demand clusters strictly on [0:train_end_idx].

        Returns:
            train_imputed: Kalman-imputed raw-scale sales on training rows
            train_log1p: log1p-stabilized sales on training rows
        """
        train_dates = bottom_sales.index[:train_end_idx]
        self.origin_date_ = train_dates[0]
        is_closed = calendar.loc[train_dates, "is_closed"].to_numpy(dtype=int)

        imputed_dict: Dict[str, pd.Series] = {}
        self.imputed_counts_ = {}
        self.price_means_ = {}
        self.price_stds_ = {}
        self.clusters_ = {}

        for sid in bottom_sales.columns:
            y_tr = bottom_sales.loc[train_dates, sid]
            y_imp, n_imp = kalman_impute_series(y_tr, is_closed)
            imputed_dict[sid] = y_imp
            self.imputed_counts_[sid] = n_imp

            p_tr = prices.loc[train_dates, sid].to_numpy(dtype=float)
            self.price_means_[sid] = float(np.nanmean(p_tr))
            self.price_stds_[sid] = float(np.nanstd(p_tr) + 1e-6)

            # Data-driven SKU regime clustering strictly from training series features
            y_open = y_imp.to_numpy()[is_closed == 0]
            zero_rate = float(np.mean(y_open == 0))
            adi, cv2, _ = syntetos_boylan_stats(y_open)

            if zero_rate >= 0.35 or adi >= 1.45:
                cluster = "intermittent"
            else:
                promo_tr = promos.loc[train_dates, sid].to_numpy(dtype=float)[is_closed == 0]
                if promo_tr.std() > 0:
                    corr_p = float(np.corrcoef(np.log1p(y_open), promo_tr)[0, 1])
                else:
                    corr_p = 0.0
                # Annual seasonality strength via R^2 of 1-harmonic annual sinusoid on log1p(y)
                t_open = np.arange(len(y_imp), dtype=float)[is_closed == 0]
                ly = np.log1p(y_open)
                X_ann = np.column_stack([
                    np.ones_like(t_open),
                    np.sin(2.0 * np.pi * t_open / 365.25),
                    np.cos(2.0 * np.pi * t_open / 365.25),
                ])
                beta, *_ = np.linalg.lstsq(X_ann, ly, rcond=None)
                pred_ann = X_ann @ beta
                ss_tot = float(np.sum((ly - ly.mean()) ** 2)) + 1e-9
                r2_ann = 1.0 - float(np.sum((ly - pred_ann) ** 2)) / ss_tot

                if corr_p >= 0.42:
                    cluster = "promo_spiky"
                elif r2_ann >= 0.30:
                    cluster = "seasonal"
                else:
                    cluster = "smooth"
            self.clusters_[sid] = cluster

        train_imputed = pd.DataFrame(imputed_dict, index=train_dates)[bottom_sales.columns]
        train_log1p = np.log1p(train_imputed)
        return train_imputed, train_log1p

    def get_exog(
        self,
        sid: str,
        dates: pd.DatetimeIndex,
        calendar: pd.DataFrame,
        promos: pd.DataFrame,
        prices: pd.DataFrame,
        include_fourier: bool = True,
    ) -> pd.DataFrame:
        """Transform dates/promos/prices using strictly train-fitted statistics."""
        assert self.origin_date_ is not None and self.price_means_ is not None and self.price_stds_ is not None
        store_code = sid.split("__")[-1] if "__" in sid else None
        return build_exog_matrix(
            dates=dates,
            calendar=calendar,
            promo=promos[sid],
            price=prices[sid],
            origin_date=self.origin_date_,
            price_mean=self.price_means_[sid],
            price_std=self.price_stds_[sid],
            fourier_order=self.fourier_order,
            include_fourier=include_fourier,
            store_code=store_code,
        )


def log1p_inverse(mu_log: np.ndarray, var_log: np.ndarray | None = None) -> np.ndarray:
    """Invert log1p transform with optional Jensen's inequality bias correction exp(mu + 0.5*var) - 1."""
    if var_log is not None:
        v = np.clip(var_log, 0.0, 2.5)
        return np.clip(np.expm1(mu_log + 0.5 * v), 0.0, None)
    return np.clip(np.expm1(mu_log), 0.0, None)


def evaluate_kalman_imputation_accuracy(ds: DemandDataset, train_end_idx: int) -> pd.DataFrame:
    """Quantify Kalman smoother recovery vs linear interpolation on true masked POS outage days."""
    if ds.bottom_sales_clean_true is None:
        return pd.DataFrame()
    train_dates = ds.dates[:train_end_idx]
    is_closed = ds.calendar.loc[train_dates, "is_closed"].to_numpy(dtype=int)
    rows = []
    for sid in ds.hierarchy.bottom_ids:
        mask = ds.pos_outage_mask.loc[train_dates, sid].to_numpy(dtype=bool)
        if not mask.any():
            continue
        y_obs = ds.bottom_sales.loc[train_dates, sid]
        y_true = ds.bottom_sales_clean_true.loc[train_dates, sid].to_numpy(dtype=float)[mask]
        y_kf, _ = kalman_impute_series(y_obs, is_closed)
        kf_vals = y_kf.to_numpy(dtype=float)[mask]
        lin_vals = y_obs.interpolate(method="time").bfill().ffill().to_numpy(dtype=float)[mask]
        rows.append({
            "series_id": sid,
            "regime": ds.meta.loc[sid, "regime"],
            "n_outage_days": int(mask.sum()),
            "kalman_mae": float(np.mean(np.abs(kf_vals - y_true))),
            "linear_mae": float(np.mean(np.abs(lin_vals - y_true))),
        })
    return pd.DataFrame(rows)
