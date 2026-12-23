"""Global ML challenger on lag, rolling, promo, holiday, and Fourier features with strict purging.

Automatically uses `lightgbm.LGBMRegressor` when installed, and otherwise uses scikit-learn's
histogram-based gradient boosted trees (`HistGradientBoostingRegressor`), clearly reporting which backend ran.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from src.data import DemandDataset
from src.models import ForecastResult

try:
    import lightgbm as lgb  # type: ignore

    HAS_LIGHTGBM = True
except ImportError:
    lgb = None
    HAS_LIGHTGBM = False


def ml_backend_name() -> str:
    """Return honest human-readable label for the active GBDT backend."""
    return "LightGBM" if HAS_LIGHTGBM else "HistGBM (sklearn)"


def _make_regressor(objective: str, quantile: float | None = None, seed: int = 42):
    if HAS_LIGHTGBM:
        params = dict(
            n_estimators=220,
            learning_rate=0.05,
            num_leaves=31,
            min_child_samples=30,
            subsample=0.85,
            colsample_bytree=0.85,
            random_state=seed,
            verbose=-1,
            n_jobs=1,
        )
        if objective == "quantile":
            params["objective"] = "quantile"
            params["alpha"] = quantile
        else:
            params["objective"] = "regression"
        return lgb.LGBMRegressor(**params)

    if objective == "quantile":
        return HistGradientBoostingRegressor(
            loss="quantile",
            quantile=quantile,
            max_iter=190,
            learning_rate=0.055,
            max_leaf_nodes=31,
            min_samples_leaf=30,
            l2_regularization=1.5,
            random_state=seed,
        )
    return HistGradientBoostingRegressor(
        loss="squared_error",
        max_iter=190,
        learning_rate=0.055,
        max_leaf_nodes=31,
        min_samples_leaf=30,
        l2_regularization=1.5,
        random_state=seed,
    )


def _build_panel_features(
    sales_mat: np.ndarray,
    prices_mat: np.ndarray,
    promos_mat: np.ndarray,
    calendar: pd.DataFrame,
    meta: pd.DataFrame,
    origin_date: pd.Timestamp,
    price_means: np.ndarray,
    horizon_max: int = 28,
    train_end_idx: int | None = None,
    target_start_idx: int | None = None,
    target_end_idx: int | None = None,
    is_inference: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build strictly leak-free direct multi-horizon panel rows using horizon-lagged origin features.

    Every row represents (series i, target day tau, origin day tau - k) with k in [1..horizon_max].
    At training time (`is_inference=False`), we enforce `tau < train_end_idx` AND origin `tau - k >= 56`
    — i.e. any pair whose target spills past the cutoff is strictly PURGED.
    """
    T, N = sales_mat.shape
    dates = calendar.index
    t_days = (dates - origin_date).days.to_numpy(dtype=float)

    # Precompute calendar arrays
    dow = calendar["dow"].to_numpy(dtype=float)
    dom = calendar["day_of_month"].to_numpy(dtype=float)
    is_weekend = calendar["is_weekend"].to_numpy(dtype=float)
    is_holiday = calendar["is_holiday"].to_numpy(dtype=float)
    is_bf = calendar["is_black_friday"].to_numpy(dtype=float)
    is_pre = calendar["is_pre_xmas"].to_numpy(dtype=float)
    is_post = calendar["is_post_xmas"].to_numpy(dtype=float)
    is_pay = calendar["is_payday"].to_numpy(dtype=float)
    is_closed = calendar["is_closed"].to_numpy(dtype=float)
    sin1 = np.sin(2.0 * np.pi * t_days / 365.25)
    cos1 = np.cos(2.0 * np.pi * t_days / 365.25)
    sin2 = np.sin(4.0 * np.pi * t_days / 365.25)
    cos2 = np.cos(4.0 * np.pi * t_days / 365.25)

    # Real M5 store-matched SNAP benefit days (shape: T x N)
    snap_mat = np.zeros((T, N), dtype=float)
    if "snap_CA" in calendar.columns:
        for j, st in enumerate(meta["store"]):
            scol = f"snap_{st.split('_')[0]}"
            if scol in calendar.columns:
                snap_mat[:, j] = calendar[scol].to_numpy(dtype=float)
    ev_nat = calendar["is_national_event"].to_numpy(dtype=float) if "is_national_event" in calendar.columns else np.zeros(T)
    ev_cul = calendar["is_cultural_event"].to_numpy(dtype=float) if "is_cultural_event" in calendar.columns else np.zeros(T)
    ev_spt = calendar["is_sporting_event"].to_numpy(dtype=float) if "is_sporting_event" in calendar.columns else np.zeros(T)

    # Post-promo flag
    prev_promo = np.vstack([np.zeros((1, N)), promos_mat[:-1]])
    post_promo = ((promos_mat == 0) & (prev_promo == 1)).astype(float)

    # Precompute causal rolling features at each origin index `o`
    df_s = pd.DataFrame(sales_mat)
    rm7 = df_s.rolling(7, min_periods=1).mean().to_numpy()
    rm14 = df_s.rolling(14, min_periods=1).mean().to_numpy()
    rm28 = df_s.rolling(28, min_periods=1).mean().to_numpy()
    rstd28 = df_s.rolling(28, min_periods=2).std().fillna(0.0).to_numpy()
    rzero28 = (df_s == 0).rolling(28, min_periods=1).mean().to_numpy()
    # Same-weekday 4-week rolling mean at origin (super informative for retail!)
    dow_rm4 = (
        sales_mat
        + np.vstack([np.zeros((7, N)), sales_mat[:-7]])
        + np.vstack([np.zeros((14, N)), sales_mat[:-14]])
        + np.vstack([np.zeros((21, N)), sales_mat[:-21]])
    ) / 4.0

    # Categorical integer codes
    stores = sorted(meta["store"].unique())
    cats = sorted(meta["category"].unique())
    store_code = np.array([stores.index(s) for s in meta["store"]], dtype=float)
    cat_code = np.array([cats.index(c) for c in meta["category"]], dtype=float)
    sku_code = np.arange(N, dtype=float)

    price_rel = prices_mat / np.maximum(price_means[None, :], 1e-6)

    X_chunks: List[np.ndarray] = []
    y_chunks: List[np.ndarray] = []
    s_chunks: List[np.ndarray] = []
    tau_chunks: List[np.ndarray] = []

    if is_inference:
        assert target_start_idx is not None and target_end_idx is not None
        origin = target_start_idx - 1
        taus = np.arange(target_start_idx, target_end_idx)
        for tau in taus:
            k = tau - origin
            if k < 1 or k > horizon_max:
                continue
            # Same-dow lag available strictly <= origin
            same_dow_lag = origin - ((origin - tau) % 7)
            if same_dow_lag > origin:
                same_dow_lag -= 7
            feats = np.column_stack([
                sku_code,
                store_code,
                cat_code,
                np.full(N, k, dtype=float),
                np.full(N, dow[tau]),
                np.full(N, dom[tau]),
                np.full(N, is_weekend[tau]),
                np.full(N, is_holiday[tau]),
                np.full(N, is_bf[tau]),
                np.full(N, is_pre[tau]),
                np.full(N, is_post[tau]),
                np.full(N, is_pay[tau]),
                np.full(N, is_closed[tau]),
                snap_mat[tau],
                np.full(N, ev_nat[tau]),
                np.full(N, ev_cul[tau]),
                np.full(N, ev_spt[tau]),
                np.full(N, sin1[tau]),
                np.full(N, cos1[tau]),
                np.full(N, sin2[tau]),
                np.full(N, cos2[tau]),
                np.full(N, t_days[tau] / 1096.0),
                promos_mat[tau],
                post_promo[tau],
                price_rel[tau],
                # Strictly origin-safe lags (<= origin!)
                sales_mat[origin],
                sales_mat[max(origin - 1, 0)],
                sales_mat[max(origin - 6, 0)],
                sales_mat[max(origin - 7, 0)],
                sales_mat[max(origin - 13, 0)],
                sales_mat[max(origin - 27, 0)],
                sales_mat[same_dow_lag],
                dow_rm4[same_dow_lag],
                rm7[origin],
                rm14[origin],
                rm28[origin],
                rstd28[origin],
                rzero28[origin],
            ])
            X_chunks.append(feats)
            y_chunks.append(np.zeros(N))
            s_chunks.append(np.arange(N))
            tau_chunks.append(np.full(N, tau))
    else:
        assert train_end_idx is not None
        # Sample horizons densely with exact purging: target tau < train_end_idx, origin o = tau - k
        # Use step=2 on origins for crisp training speed across 36 series (~150k rows -> ~100k rows)
        horizon_grid = [1, 3, 7, 10, 14, 18, 21, 24, 28]
        for origin in range(56, train_end_idx - 1, 2):
            for k in horizon_grid:
                tau = origin + k
                if tau >= train_end_idx:
                    continue  # EXPLICIT PURGE: never include any target past cutoff!
                same_dow_lag = origin - ((origin - tau) % 7)
                if same_dow_lag > origin:
                    same_dow_lag -= 7
                feats = np.column_stack([
                    sku_code,
                    store_code,
                    cat_code,
                    np.full(N, k, dtype=float),
                    np.full(N, dow[tau]),
                    np.full(N, dom[tau]),
                    np.full(N, is_weekend[tau]),
                    np.full(N, is_holiday[tau]),
                    np.full(N, is_bf[tau]),
                    np.full(N, is_pre[tau]),
                    np.full(N, is_post[tau]),
                    np.full(N, is_pay[tau]),
                    np.full(N, is_closed[tau]),
                    snap_mat[tau],
                    np.full(N, ev_nat[tau]),
                    np.full(N, ev_cul[tau]),
                    np.full(N, ev_spt[tau]),
                    np.full(N, sin1[tau]),
                    np.full(N, cos1[tau]),
                    np.full(N, sin2[tau]),
                    np.full(N, cos2[tau]),
                    np.full(N, t_days[tau] / 1096.0),
                    promos_mat[tau],
                    post_promo[tau],
                    price_rel[tau],
                    sales_mat[origin],
                    sales_mat[origin - 1],
                    sales_mat[origin - 6],
                    sales_mat[origin - 7],
                    sales_mat[origin - 13],
                    sales_mat[origin - 27],
                    sales_mat[same_dow_lag],
                    dow_rm4[same_dow_lag],
                    rm7[origin],
                    rm14[origin],
                    rm28[origin],
                    rstd28[origin],
                    rzero28[origin],
                ])
                X_chunks.append(feats)
                y_chunks.append(sales_mat[tau])
                s_chunks.append(np.arange(N))
                tau_chunks.append(np.full(N, tau))

    return (
        np.vstack(X_chunks),
        np.concatenate(y_chunks),
        np.concatenate(s_chunks),
        np.concatenate(tau_chunks),
    )


def fit_predict_global_gbdt(
    ds: DemandDataset,
    train_imputed: pd.DataFrame,
    train_end_idx: int,
    h: int = 28,
    seed: int = 42,
    fit_quantiles: bool = True,
) -> Dict[str, ForecastResult]:
    """Fit global cross-SKU GBDT (log1p target) with purged origin-target pairs and return per-SKU forecasts."""
    bottom_ids = ds.hierarchy.bottom_ids
    N = len(bottom_ids)
    # Build full raw sales array using imputed training + zeros placeholder ONLY for tau >= train_end_idx (never read at inference!)
    sales_mat = np.zeros((len(ds.dates), N), dtype=float)
    sales_mat[:train_end_idx] = train_imputed[bottom_ids].to_numpy(dtype=float)

    prices_mat = ds.prices[bottom_ids].to_numpy(dtype=float)
    promos_mat = ds.promos[bottom_ids].to_numpy(dtype=float)
    price_means = np.nanmean(prices_mat[:train_end_idx], axis=0)
    origin_date = ds.dates[0]

    X_tr, y_tr_raw, s_tr, _ = _build_panel_features(
        sales_mat=sales_mat,
        prices_mat=prices_mat,
        promos_mat=promos_mat,
        calendar=ds.calendar,
        meta=ds.meta.loc[bottom_ids],
        origin_date=origin_date,
        price_means=price_means,
        horizon_max=h,
        train_end_idx=train_end_idx,
        is_inference=False,
    )
    y_tr_log = np.log1p(np.clip(y_tr_raw, 0.0, None))

    mean_model = _make_regressor("squared_error", seed=seed)
    mean_model.fit(X_tr, y_tr_log)

    tr_pred_log = mean_model.predict(X_tr)
    resid_log = y_tr_log - tr_pred_log
    sku_sd_log = np.array([
        float(np.std(resid_log[s_tr == i], ddof=1)) if np.sum(s_tr == i) > 5 else 0.30
        for i in range(N)
    ])

    q_models: Dict[float, object] = {}
    if fit_quantiles:
        for q in (0.025, 0.10, 0.50, 0.90, 0.975):
            qm = _make_regressor("quantile", quantile=q, seed=seed)
            qm.fit(X_tr, y_tr_log)
            q_models[q] = qm

    X_te, _, s_te, tau_te = _build_panel_features(
        sales_mat=sales_mat,
        prices_mat=prices_mat,
        promos_mat=promos_mat,
        calendar=ds.calendar,
        meta=ds.meta.loc[bottom_ids],
        origin_date=origin_date,
        price_means=price_means,
        horizon_max=h,
        target_start_idx=train_end_idx,
        target_end_idx=train_end_idx + h,
        is_inference=True,
    )

    pred_mean_log = mean_model.predict(X_te)
    q_preds_log: Dict[float, np.ndarray] = {}
    if fit_quantiles:
        for q, qm in q_models.items():
            q_preds_log[q] = qm.predict(X_te)

    is_closed_fut = ds.calendar["is_closed"].iloc[train_end_idx : train_end_idx + h].to_numpy(dtype=int)
    results: Dict[str, ForecastResult] = {}
    name = ml_backend_name()

    for i, sid in enumerate(bottom_ids):
        mask = s_te == i
        order = np.argsort(tau_te[mask])
        mu_l = pred_mean_log[mask][order]
        sd_l = np.full(h, max(sku_sd_log[i], 0.08))
        # Duan's non-parametric smearing correction (avoids Gaussian 0.5*var blow-up on stockout SKUs)
        r_i = resid_log[s_tr == i]
        if len(r_i) > 20:
            lo_r, hi_r = np.quantile(r_i, [0.02, 0.98])
            r_i = np.clip(r_i, lo_r, hi_r)
        smear_i = float(np.clip(np.mean(np.exp(np.clip(r_i, -1.5, 1.5))), 0.92, 1.22)) if len(r_i) > 5 else 1.0
        mean_raw = np.clip(smear_i * np.exp(mu_l) - 1.0, 0.0, None)
        if fit_quantiles:
            qs = {q: np.clip(np.expm1(q_preds_log[q][mask][order]), 0.0, None) for q in sorted(q_preds_log.keys())}
            # Guarantee non-crossing quantiles
            q_keys = sorted(qs.keys())
            q_mat = np.vstack([qs[q] for q in q_keys])
            q_mat = np.maximum.accumulate(q_mat, axis=0)
            qs = {q_keys[r]: q_mat[r] for r in range(len(q_keys))}
        else:
            from src.models import lognormal_quantiles

            qs = lognormal_quantiles(mu_l, sd_l)

        mean_raw = np.where(is_closed_fut == 1, 0.0, mean_raw)
        qs = {q: np.where(is_closed_fut == 1, 0.0, v) for q, v in qs.items()}
        std_raw = np.maximum((qs[0.90] - qs[0.10]) / (2.0 * 1.281552), 0.05)

        # Store training residual sample (horizon=7 proxy or pooled) for diagnostics
        res_i = y_tr_raw[s_tr == i] - np.clip(np.expm1(tr_pred_log[s_tr == i]), 0.0, None)
        results[sid] = ForecastResult(
            model_name=name,
            mean=mean_raw,
            std=std_raw,
            quantiles=qs,
            fitted=np.clip(np.expm1(tr_pred_log[s_tr == i]), 0.0, None),
            residuals=res_i,
            extra={"backend": name, "n_train_rows": int(len(y_tr_raw))},
        )
    return results
