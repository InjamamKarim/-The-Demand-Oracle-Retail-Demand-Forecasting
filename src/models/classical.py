"""Classical parametric & state-space models:
02 ETS (Holt-Winters AAA), 03 AR(p) regularized + exog, 05 Cluster-selected ARIMA,
06 SARIMA(s=7) + annual Fourier, 09 State Space Unobserved Components (Kalman).
"""

from __future__ import annotations

import warnings
from typing import Tuple

import numpy as np
from sklearn.linear_model import Ridge
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.statespace.structural import UnobservedComponents

from src.models import ForecastResult, gaussian_quantiles, lognormal_quantiles
from src.preprocess import log1p_inverse


def fit_predict_ets(
    y_train: np.ndarray,
    h: int = 28,
    season: int = 7,
    is_closed_future: np.ndarray | None = None,
) -> ForecastResult:
    """02 Exponential Smoothing — ETS(A,A,A) damped Holt-Winters on log1p scale."""
    ly = np.log1p(np.clip(np.asarray(y_train, dtype=float), 0.0, None))
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            mod = ExponentialSmoothing(
                ly,
                trend="add",
                damped_trend=True,
                seasonal="add",
                seasonal_periods=season,
                initialization_method="estimated",
            )
            res = mod.fit(optimized=True, use_brute=False)
        mu_log = np.asarray(res.forecast(h), dtype=float)
        fitted_log = np.asarray(res.fittedvalues, dtype=float)
    except Exception:
        # Robust additive fallback without trend
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            mod = ExponentialSmoothing(ly, trend=None, seasonal="add", seasonal_periods=season, initialization_method="estimated")
            res = mod.fit(optimized=True)
        mu_log = np.asarray(res.forecast(h), dtype=float)
        fitted_log = np.asarray(res.fittedvalues, dtype=float)

    resid_log = ly - fitted_log
    sigma_log = float(np.nanstd(resid_log[season:], ddof=1)) if len(resid_log) > season + 5 else 0.25
    # Mildly growing predictive horizon sd
    sd_log = sigma_log * np.sqrt(1.0 + 0.03 * np.arange(h))
    mean = log1p_inverse(mu_log, sd_log ** 2)
    qs = lognormal_quantiles(mu_log, sd_log)
    if is_closed_future is not None:
        mean = np.where(is_closed_future == 1, 0.0, mean)
        qs = {q: np.where(is_closed_future == 1, 0.0, v) for q, v in qs.items()}

    fitted = log1p_inverse(fitted_log)
    resid = np.asarray(y_train, dtype=float) - fitted
    std = np.maximum((qs[0.90] - qs[0.10]) / (2.0 * 1.281552), 0.05)
    return ForecastResult(model_name="ETS", mean=mean, std=std, quantiles=qs, fitted=fitted, residuals=resid)


def fit_predict_ar_ridge(
    y_train: np.ndarray,
    exog_train: np.ndarray,
    exog_future: np.ndarray,
    h: int = 28,
    lags: Tuple[int, ...] = (1, 2, 3, 4, 5, 6, 7, 14, 21, 28),
    alpha: float = 10.0,
    is_closed_future: np.ndarray | None = None,
) -> ForecastResult:
    """03 AR(p) model with regularized lag coefficients (Ridge) and exogenous calendar/promo/Fourier."""
    ly = np.log1p(np.clip(np.asarray(y_train, dtype=float), 0.0, None))
    max_lag = max(lags)
    rows_X = []
    rows_y = []
    for t in range(max_lag, len(ly)):
        lag_feats = [ly[t - k] for k in lags]
        rows_X.append(np.concatenate([lag_feats, exog_train[t]]))
        rows_y.append(ly[t])
    X = np.asarray(rows_X, dtype=float)
    target = np.asarray(rows_y, dtype=float)

    model = Ridge(alpha=alpha)
    model.fit(X, target)
    fitted_log = np.full_like(ly, np.nan)
    fitted_log[max_lag:] = model.predict(X)
    resid_log = target - fitted_log[max_lag:]
    sigma_log = float(np.std(resid_log, ddof=1))

    # Recursive multi-step forecast
    history = list(ly)
    mu_log = np.empty(h, dtype=float)
    for step in range(h):
        cur_t = len(history)
        lag_feats = [history[cur_t - k] for k in lags]
        x_step = np.concatenate([lag_feats, exog_future[step]]).reshape(1, -1)
        pred_t = float(model.predict(x_step)[0])
        mu_log[step] = pred_t
        history.append(pred_t)

    sd_log = sigma_log * np.sqrt(1.0 + 0.025 * np.arange(h))
    mean = log1p_inverse(mu_log, sd_log ** 2)
    qs = lognormal_quantiles(mu_log, sd_log)
    if is_closed_future is not None:
        mean = np.where(is_closed_future == 1, 0.0, mean)
        qs = {q: np.where(is_closed_future == 1, 0.0, v) for q, v in qs.items()}

    fitted = np.full_like(ly, np.nan)
    fitted[max_lag:] = log1p_inverse(fitted_log[max_lag:])
    resid = np.asarray(y_train, dtype=float)[max_lag:] - fitted[max_lag:]
    std = np.maximum((qs[0.90] - qs[0.10]) / (2.0 * 1.281552), 0.05)
    return ForecastResult(model_name="AR-Ridge", mean=mean, std=std, quantiles=qs, fitted=fitted, residuals=resid)


def _reg_decompose(
    ly: np.ndarray,
    exog_train: np.ndarray | None,
    exog_future: np.ndarray | None,
    h: int,
    alpha: float = 0.5,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Fast regularized regression pre-step for exogenous promo/holiday/Fourier terms.

    Returns (resid_train, reg_fitted_train, reg_pred_future, reg_var_adj).
    Joint MLE over 14 exog + ARMA parameters in statsmodels takes ~6-7s/series; modeling
    regression-with-ARIMA/SARIMA/UCM-errors via two-stage Ridge+MLE runs ~20x faster with
    more reliable convergence (exact joint SARIMAX MLE is also demonstrated in Stage 7 notebook).
    """
    if exog_train is None or exog_future is None or exog_train.shape[1] == 0:
        return ly, np.zeros_like(ly), np.zeros(h, dtype=float), 0.0
    reg = Ridge(alpha=alpha)
    reg.fit(exog_train, ly)
    fit_tr = reg.predict(exog_train)
    pred_fu = reg.predict(exog_future)
    # Tiny parameter estimation uncertainty adjustment (k / n * var)
    return ly - fit_tr, fit_tr, pred_fu, float(exog_train.shape[1] / max(len(ly), 1))


def fit_predict_arima(
    y_train: np.ndarray,
    exog_train: np.ndarray | None,
    exog_future: np.ndarray | None,
    order: Tuple[int, int, int] = (2, 0, 1),
    h: int = 28,
    is_closed_future: np.ndarray | None = None,
) -> ForecastResult:
    """05 ARIMA(p,d,q) with cluster-selected order and regression-with-ARIMA-errors via MLE."""
    ly = np.log1p(np.clip(np.asarray(y_train, dtype=float), 0.0, None))
    resid_in, reg_tr, reg_fu, dof_adj = _reg_decompose(ly, exog_train, exog_future, h=h)
    p, d, q = order
    trend = "c" if d == 0 else "n"
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            mod = SARIMAX(
                resid_in,
                order=order,
                trend=trend,
                enforce_stationarity=True,
                enforce_invertibility=True,
                concentrate_scale=True,
            )
            res = mod.fit(disp=False, maxiter=40)
        fc = res.get_forecast(steps=h)
        mu_log = reg_fu + np.asarray(fc.predicted_mean, dtype=float)
        var_log = np.maximum(np.asarray(fc.var_pred_mean, dtype=float) * (1.0 + dof_adj), 1e-4)
        fitted_log = reg_tr + np.asarray(res.fittedvalues, dtype=float)
    except Exception:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            mod = SARIMAX(resid_in, order=(1, 1, 1), enforce_stationarity=False, enforce_invertibility=False, concentrate_scale=True)
            res = mod.fit(disp=False, maxiter=30)
        fc = res.get_forecast(steps=h)
        mu_log = reg_fu + np.asarray(fc.predicted_mean, dtype=float)
        var_log = np.maximum(np.asarray(fc.var_pred_mean, dtype=float) * (1.0 + dof_adj), 1e-4)
        fitted_log = reg_tr + np.asarray(res.fittedvalues, dtype=float)

    sd_log = np.sqrt(np.clip(var_log, 1e-4, 2.0))
    mean = log1p_inverse(mu_log, var_log)
    qs = lognormal_quantiles(mu_log, sd_log)
    if is_closed_future is not None:
        mean = np.where(is_closed_future == 1, 0.0, mean)
        qs = {qv: np.where(is_closed_future == 1, 0.0, v) for qv, v in qs.items()}
    fitted = log1p_inverse(fitted_log)
    resid = np.asarray(y_train, dtype=float)[10:] - fitted[10:]
    std = np.maximum((qs[0.90] - qs[0.10]) / (2.0 * 1.281552), 0.05)
    return ForecastResult(
        model_name="ARIMA",
        mean=mean,
        std=std,
        quantiles=qs,
        fitted=fitted,
        residuals=resid,
        extra={"order": str(order)},
    )


def fit_predict_sarima(
    y_train: np.ndarray,
    exog_train: np.ndarray | None,
    exog_future: np.ndarray | None,
    order: Tuple[int, int, int] = (1, 0, 1),
    seasonal_order: Tuple[int, int, int, int] = (1, 1, 1, 7),
    h: int = 28,
    is_closed_future: np.ndarray | None = None,
) -> ForecastResult:
    """06 SARIMA(p,d,q)(P,D,Q)_7 with annual Fourier + promo/holiday regression errors."""
    ly = np.log1p(np.clip(np.asarray(y_train, dtype=float), 0.0, None))
    resid_in, reg_tr, reg_fu, dof_adj = _reg_decompose(ly, exog_train, exog_future, h=h)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            mod = SARIMAX(
                resid_in,
                order=order,
                seasonal_order=seasonal_order,
                enforce_stationarity=False,
                enforce_invertibility=False,
                concentrate_scale=True,
            )
            res = mod.fit(disp=False, maxiter=35)
        fc = res.get_forecast(steps=h)
        mu_log = reg_fu + np.asarray(fc.predicted_mean, dtype=float)
        var_log = np.maximum(np.asarray(fc.var_pred_mean, dtype=float) * (1.0 + dof_adj), 1e-4)
        fitted_log = reg_tr + np.asarray(res.fittedvalues, dtype=float)
    except Exception:
        return fit_predict_ets(y_train, h=h, is_closed_future=is_closed_future)

    sd_log = np.sqrt(np.clip(var_log, 1e-4, 2.0))
    mean = log1p_inverse(mu_log, var_log)
    qs = lognormal_quantiles(mu_log, sd_log)
    if is_closed_future is not None:
        mean = np.where(is_closed_future == 1, 0.0, mean)
        qs = {q: np.where(is_closed_future == 1, 0.0, v) for q, v in qs.items()}
    fitted = log1p_inverse(fitted_log)
    resid = np.asarray(y_train, dtype=float)[14:] - fitted[14:]
    std = np.maximum((qs[0.90] - qs[0.10]) / (2.0 * 1.281552), 0.05)
    return ForecastResult(
        model_name="SARIMA",
        mean=mean,
        std=std,
        quantiles=qs,
        fitted=fitted,
        residuals=resid,
        extra={"order": f"{order}x{seasonal_order}"},
    )


def fit_predict_ucm(
    y_train: np.ndarray,
    exog_train: np.ndarray | None,
    exog_future: np.ndarray | None,
    h: int = 28,
    season: int = 7,
    is_closed_future: np.ndarray | None = None,
) -> ForecastResult:
    """09 State Space Unobserved Components Model (local linear trend + stochastic weekly seasonal + exog errors)."""
    ly = np.log1p(np.clip(np.asarray(y_train, dtype=float), 0.0, None))
    resid_in, reg_tr, reg_fu, dof_adj = _reg_decompose(ly, exog_train, exog_future, h=h)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            mod = UnobservedComponents(
                resid_in,
                level="local level",
                trend=True,
                stochastic_trend=False,
                seasonal=season,
                stochastic_seasonal=True,
            )
            res = mod.fit(disp=False, maxiter=40)
        fc = res.get_forecast(steps=h)
        mu_log = reg_fu + np.asarray(fc.predicted_mean, dtype=float)
        var_log = np.maximum(np.asarray(fc.var_pred_mean, dtype=float) * (1.0 + dof_adj), 1e-4)
        fitted_log = reg_tr + np.asarray(res.fittedvalues, dtype=float)
    except Exception:
        return fit_predict_ets(y_train, h=h, is_closed_future=is_closed_future)

    sd_log = np.sqrt(np.clip(var_log, 1e-4, 2.0))
    mean = log1p_inverse(mu_log, var_log)
    qs = lognormal_quantiles(mu_log, sd_log)
    if is_closed_future is not None:
        mean = np.where(is_closed_future == 1, 0.0, mean)
        qs = {q: np.where(is_closed_future == 1, 0.0, v) for q, v in qs.items()}
    fitted = log1p_inverse(fitted_log)
    resid = np.asarray(y_train, dtype=float)[14:] - fitted[14:]
    std = np.maximum((qs[0.90] - qs[0.10]) / (2.0 * 1.281552), 0.05)
    return ForecastResult(model_name="StateSpace-UCM", mean=mean, std=std, quantiles=qs, fitted=fitted, residuals=resid)
