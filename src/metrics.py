"""Evaluation metrics: exact M5 WRMSSE, RMSSE, MASE, sMAPE, safe MAPE, Pinball loss, CRPS, coverage, newsvendor cost."""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import pandas as pd

from src.config import HierarchySpec


def rmsse_series(y_train: np.ndarray, y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Exact M5 RMSSE for a single series using lag-1 squared differences over training window."""
    y_tr = np.asarray(y_train, dtype=float)
    y_tr = y_tr[np.isfinite(y_tr)]
    # Trim leading zeros per M5 convention
    nz = np.where(y_tr > 0)[0]
    if len(nz) > 0:
        y_tr = y_tr[nz[0]:]
    if len(y_tr) < 2:
        return np.nan
    denom = float(np.mean(np.diff(y_tr) ** 2))
    if denom <= 1e-12:
        return np.nan
    num = float(np.mean((np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float)) ** 2))
    return float(np.sqrt(num / denom))


def compute_wrmsse(
    all_train: pd.DataFrame,
    all_true: pd.DataFrame,
    all_pred: pd.DataFrame,
    bottom_prices_train: pd.DataFrame,
    hierarchy: HierarchySpec,
    weight_window: int = 28,
) -> Tuple[float, pd.DataFrame]:  # type: ignore[name-defined]
    """Compute exact M5-style hierarchical WRMSSE across all levels (equal weight per level)."""
    # Dollar revenue weights from last `weight_window` training days
    recent_sales = np.clip(all_train[hierarchy.bottom_ids].iloc[-weight_window:].to_numpy(dtype=float), 0.0, None)
    recent_prices = bottom_prices_train[hierarchy.bottom_ids].iloc[-weight_window:].to_numpy(dtype=float)
    bottom_rev = np.nansum(recent_sales * recent_prices, axis=0)
    all_rev = hierarchy.S @ bottom_rev
    rev_map = {nid: float(all_rev[i]) for i, nid in enumerate(hierarchy.all_ids)}

    n_levels = len(hierarchy.levels)
    rows = []
    for lvl, nids in hierarchy.levels.items():
        lvl_rev_total = sum(rev_map[nid] for nid in nids) + 1e-12
        for nid in nids:
            r = rmsse_series(
                all_train[nid].to_numpy(dtype=float),
                all_true[nid].to_numpy(dtype=float),
                all_pred[nid].to_numpy(dtype=float),
            )
            w_within = rev_map[nid] / lvl_rev_total
            w_global = w_within / n_levels
            rows.append({
                "node_id": nid,
                "level": lvl,
                "rmsse": r,
                "dollar_weight_level": w_within,
                "wrmsse_weight": w_global,
                "weighted_rmsse": r * w_global if np.isfinite(r) else 0.0,
            })
    detail = pd.DataFrame(rows).set_index("node_id")
    # Renormalize in case any series returned NaN
    valid = detail["rmsse"].notna()
    wrmsse = float(detail.loc[valid, "weighted_rmsse"].sum() / detail.loc[valid, "wrmsse_weight"].sum())
    return wrmsse, detail


def mase_series(y_train: np.ndarray, y_true: np.ndarray, y_pred: np.ndarray, season: int = 7) -> float:
    """MASE scaled by in-sample seasonal naive (lag=7) MAE."""
    y_tr = np.asarray(y_train, dtype=float)
    y_tr = y_tr[np.isfinite(y_tr)]
    if len(y_tr) <= season:
        return np.nan
    denom = float(np.mean(np.abs(y_tr[season:] - y_tr[:-season])))
    if denom <= 1e-12:
        denom = float(np.mean(np.abs(np.diff(y_tr))))
    if denom <= 1e-12:
        return np.nan
    num = float(np.mean(np.abs(np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float))))
    return float(num / denom)


def smape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Symmetric MAPE (%) with zero-zero pairs defined as 0."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    denom = np.abs(yt) + np.abs(yp)
    out = np.zeros_like(yt, dtype=float)
    mask = denom > 1e-12
    out[mask] = 200.0 * np.abs(yt[mask] - yp[mask]) / denom[mask]
    return float(np.mean(out))


def safe_mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """MAPE (%) evaluated strictly on strictly positive actual days (avoids division by zero)."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    mask = yt > 0
    if not mask.any():
        return np.nan
    return float(100.0 * np.mean(np.abs(yt[mask] - yp[mask]) / yt[mask]))


def wape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Weighted Absolute Percentage Error (total |err| / total actual, %)."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    denom = float(np.sum(np.abs(yt)))
    if denom <= 1e-12:
        return np.nan
    return float(100.0 * np.sum(np.abs(yt - yp)) / denom)


def pinball_loss(y_true: np.ndarray, y_q: np.ndarray, q: float) -> float:
    """Quantile (pinball) loss at nominal quantile level q in (0, 1)."""
    e = np.asarray(y_true, dtype=float) - np.asarray(y_q, dtype=float)
    return float(np.mean(np.maximum(q * e, (q - 1.0) * e)))


def crps_from_quantiles(y_true: np.ndarray, quantile_preds: Dict[float, np.ndarray]) -> float:
    """Proper scoring rule CRPS approximated as 2 * mean pinball loss over available quantile grid."""
    qs = sorted(quantile_preds.keys())
    losses = [pinball_loss(y_true, quantile_preds[q], q) for q in qs]
    return float(2.0 * np.mean(losses))


def crps_gaussian(y_true: np.ndarray, mu: np.ndarray, sigma: np.ndarray) -> float:
    """Exact closed-form CRPS for Gaussian predictive distribution N(mu, sigma^2)."""
    from scipy.stats import norm

    s = np.maximum(np.asarray(sigma, dtype=float), 1e-6)
    z = (np.asarray(y_true, dtype=float) - np.asarray(mu, dtype=float)) / s
    crps = s * (z * (2.0 * norm.cdf(z) - 1.0) + 2.0 * norm.pdf(z) - 1.0 / np.sqrt(np.pi))
    return float(np.mean(crps))


def empirical_coverage(y_true: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> float:
    """Fraction of realized values falling inside [lo, hi]."""
    yt = np.asarray(y_true, dtype=float)
    return float(np.mean((yt >= lo) & (yt <= hi)))


def newsvendor_cost(
    y_true: np.ndarray,
    order_qty: np.ndarray,
    unit_prices: np.ndarray,
    holding_frac: float = 0.12,
    stockout_frac: float = 0.45,
) -> float:
    """Total asymmetric inventory cost ($): over-order holding/markdown + under-order stockout loss."""
    yt = np.asarray(y_true, dtype=float)
    oq = np.clip(np.asarray(order_qty, dtype=float), 0.0, None)
    up = np.asarray(unit_prices, dtype=float)
    over = np.maximum(oq - yt, 0.0)
    under = np.maximum(yt - oq, 0.0)
    return float(np.sum(over * up * holding_frac + under * up * stockout_frac))
