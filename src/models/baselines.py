"""01 Moving Average baselines (MA-7, MA-28) and Seasonal Naive (s=7) benchmark."""

from __future__ import annotations

import numpy as np

from src.models import ForecastResult, gaussian_quantiles


def fit_predict_ma(y_train: np.ndarray, h: int = 28, window: int = 7) -> ForecastResult:
    """Simple Moving Average baseline (flat forecast equal to trailing `window` mean)."""
    y = np.asarray(y_train, dtype=float)
    w = min(window, len(y))
    level = float(np.mean(y[-w:]))
    mean = np.full(h, max(level, 0.0))

    # In-sample one-step-ahead fitted values (strictly causal)
    fitted = np.full_like(y, np.nan)
    for t in range(w, len(y)):
        fitted[t] = np.mean(y[t - w : t])
    resid = y[w:] - fitted[w:]
    sigma = float(np.nanstd(resid, ddof=1)) if len(resid) > 2 else max(level * 0.25, 0.5)
    # Random-walk-scaled horizon uncertainty
    std = np.full(h, sigma) * np.sqrt(1.0 + np.arange(h) / max(w, 1.0))
    return ForecastResult(
        model_name=f"MA-{window}",
        mean=mean,
        std=std,
        quantiles=gaussian_quantiles(mean, std),
        fitted=fitted,
        residuals=resid,
    )


def fit_predict_seasonal_naive(y_train: np.ndarray, h: int = 28, season: int = 7, is_closed_future: np.ndarray | None = None) -> ForecastResult:
    """Industry-standard Seasonal Naive benchmark repeating last `season` observations."""
    y = np.asarray(y_train, dtype=float)
    last_season = y[-season:]
    mean = np.tile(last_season, int(np.ceil(h / season)))[:h].astype(float)
    mean = np.clip(mean, 0.0, None)
    if is_closed_future is not None:
        mean = np.where(is_closed_future == 1, 0.0, mean)

    fitted = np.full_like(y, np.nan)
    fitted[season:] = y[:-season]
    resid = y[season:] - fitted[season:]
    sigma = float(np.nanstd(resid, ddof=1)) if len(resid) > 2 else max(float(np.mean(y)) * 0.3, 0.5)
    # Multi-step seasonal naive variance grows with number of complete seasonal cycles ahead
    k_cycles = np.floor(np.arange(h) / season) + 1.0
    std = sigma * np.sqrt(k_cycles)
    if is_closed_future is not None:
        std = np.where(is_closed_future == 1, 0.0, std)
    return ForecastResult(
        model_name="SeasonalNaive",
        mean=mean,
        std=std,
        quantiles=gaussian_quantiles(mean, std),
        fitted=fitted,
        residuals=resid,
    )
