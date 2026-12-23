"""Hierarchical reconciliation: Bottom-Up, OLS, and MinT-shrink (Wickramasuriya et al. 2019)."""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import pandas as pd

from src.config import HierarchySpec


def schafer_strimmer_shrinkage(residuals: np.ndarray) -> Tuple[np.ndarray, float]:
    """Ledoit-Wolf / Schäfer-Strimmer shrinkage estimator of residual covariance toward its diagonal.

    `residuals` shape: (T, n_all). Returns (W_shrunk, shrinkage_intensity_lambda).
    """
    E = np.asarray(residuals, dtype=float)
    E = E[np.all(np.isfinite(E), axis=1)]
    T, m = E.shape
    if T < 5:
        diag = np.maximum(np.nanvar(residuals, axis=0), 1e-4)
        return np.diag(diag), 1.0

    # Sample covariance (centered)
    Ec = E - np.mean(E, axis=0, keepdims=True)
    S = (Ec.T @ Ec) / max(T - 1, 1)
    d = np.diag(S).copy()
    d = np.maximum(d, 1e-6)
    target = np.diag(d)

    # Optimal shrinkage intensity in [0, 1] using Schäfer & Strimmer (2005) correlation formula
    std = np.sqrt(d)
    R = S / np.outer(std, std)
    Z = Ec / std[None, :]

    # Variance of empirical correlations r_ij
    var_r = np.zeros((m, m), dtype=float)
    for t_idx in range(T):
        outer = np.outer(Z[t_idx], Z[t_idx])
        var_r += (outer - R) ** 2
    var_r *= T / max((T - 1) ** 3, 1)
    np.fill_diagonal(var_r, 0.0)

    R_off = R.copy()
    np.fill_diagonal(R_off, 0.0)
    denom = float(np.sum(R_off ** 2))
    lam = float(np.sum(var_r) / denom) if denom > 1e-12 else 1.0
    lam = float(np.clip(lam, 0.0, 1.0))

    W = lam * target + (1.0 - lam) * S
    # Ensure strict positive definiteness via tiny ridge jitter
    eig_min = float(np.min(np.linalg.eigvalsh(W)))
    if eig_min <= 1e-8:
        W += np.eye(m) * (abs(eig_min) + 1e-6)
    return W, lam


def reconciliation_matrix(S: np.ndarray, method: str = "MinT-shrink", W: np.ndarray | None = None) -> np.ndarray:
    """Compute reconciliation projection P = S G mapping base forecasts y_hat -> coherent y_tilde."""
    m, n_b = S.shape
    if method == "BottomUp":
        G = np.zeros((n_b, m), dtype=float)
        # Assumes bottom rows are the LAST n_b rows of S (guaranteed by build_hierarchy)
        G[:, m - n_b :] = np.eye(n_b)
        return S @ G
    elif method == "OLS":
        G = np.linalg.pinv(S.T @ S) @ S.T
        return S @ G
    elif method == "MinT-shrink":
        if W is None:
            raise ValueError("MinT-shrink requires residual covariance matrix W.")
        W_inv_S = np.linalg.solve(W, S)
        lhs = S.T @ W_inv_S
        G = np.linalg.solve(lhs, W_inv_S.T)
        return S @ G
    else:
        raise ValueError(f"Unknown reconciliation method: {method}")


def reconcile_forecasts(
    base_all_forecasts: pd.DataFrame,
    hierarchy: HierarchySpec,
    method: str = "MinT-shrink",
    W: np.ndarray | None = None,
    enforce_nonneg: bool = True,
) -> Tuple[pd.DataFrame, float]:
    """Reconcile base forecasts of shape (h, n_all) -> coherent forecasts of shape (h, n_all).

    Returns (reconciled_df, max_coherence_error).
    """
    S = hierarchy.S
    cols = hierarchy.all_ids
    Y_hat = base_all_forecasts[cols].to_numpy(dtype=float)  # (h, n_all)
    P = reconciliation_matrix(S, method=method, W=W)
    Y_tilde = (P @ Y_hat.T).T  # (h, n_all)

    if enforce_nonneg:
        # Clip bottom-level forecasts to >=0 and re-aggregate via S to preserve exact coherence!
        n_b = len(hierarchy.bottom_ids)
        b_tilde = np.clip(Y_tilde[:, -n_b:], 0.0, None)
        Y_tilde = b_tilde @ S.T

    # Verify coherence error: max |Y_tilde - S @ bottom_tilde|
    n_b = len(hierarchy.bottom_ids)
    coherence_err = float(np.max(np.abs(Y_tilde - Y_tilde[:, -n_b:] @ S.T)))
    return pd.DataFrame(Y_tilde, index=base_all_forecasts.index, columns=cols), coherence_err


def reconcile_predictive_std(
    base_stds: pd.DataFrame,
    hierarchy: HierarchySpec,
    method: str = "MinT-shrink",
    W: np.ndarray | None = None,
) -> pd.DataFrame:
    """Propagate diagonal base predictive variance through projection P = S G (conservative coherent std)."""
    S = hierarchy.S
    cols = hierarchy.all_ids
    P = reconciliation_matrix(S, method=method, W=W)
    sigs = base_stds[cols].to_numpy(dtype=float)
    out = np.zeros_like(sigs)
    # If residual correlation matrix from W is available, blend it for realistic aggregate variance
    if method == "MinT-shrink" and W is not None:
        d = np.sqrt(np.maximum(np.diag(W), 1e-8))
        corr = W / np.outer(d, d)
        for t in range(sigs.shape[0]):
            cov_t = np.outer(sigs[t], sigs[t]) * corr
            rec_cov = P @ cov_t @ P.T
            out[t] = np.sqrt(np.maximum(np.diag(rec_cov), 1e-6))
    else:
        P2 = P ** 2
        for t in range(sigs.shape[0]):
            out[t] = np.sqrt(np.maximum(P2 @ (sigs[t] ** 2), 1e-6))
    return pd.DataFrame(out, index=base_stds.index, columns=cols)


def _build_node_exog(
    dates: pd.DatetimeIndex,
    calendar: pd.DataFrame,
    promos_node: np.ndarray,
    origin_date: pd.Timestamp,
    node_id: str,
    fourier_order: int = 3,
) -> np.ndarray:
    """Build exogenous features (promo fraction, SNAP, holidays, annual Fourier) for upper hierarchy nodes."""
    cal = calendar.loc[dates]
    t = (dates - origin_date).days.to_numpy(dtype=float)
    cols = [
        promos_node,
        cal["is_pre_xmas"].to_numpy(dtype=float),
        cal["is_post_xmas"].to_numpy(dtype=float),
        cal["is_holiday"].to_numpy(dtype=float),
        cal["is_payday"].to_numpy(dtype=float),
    ]
    if "snap_CA" in cal.columns and "snap_TX" in cal.columns:
        if node_id.startswith("CA_"):
            cols.append(cal["snap_CA"].to_numpy(dtype=float))
        elif node_id.startswith("TX_"):
            cols.append(cal["snap_TX"].to_numpy(dtype=float))
        elif node_id.startswith("WI_") and "snap_WI" in cal.columns:
            cols.append(cal["snap_WI"].to_numpy(dtype=float))
        else:
            cols.append(0.5 * (cal["snap_CA"].to_numpy(dtype=float) + cal["snap_TX"].to_numpy(dtype=float)))
    if "is_national_event" in cal.columns:
        cols.append(cal["is_national_event"].to_numpy(dtype=float))
        cols.append(cal["is_cultural_event"].to_numpy(dtype=float))
        cols.append(cal["is_sporting_event"].to_numpy(dtype=float))
    # Deterministic day-of-week dummies for upper-level base models
    dow_arr = cal["dow"].to_numpy(dtype=int)
    for d_i in range(6):
        cols.append((dow_arr == d_i).astype(float))
    for k in range(1, fourier_order + 1):
        ang = 2.0 * np.pi * k * t / 365.25
        cols.extend([np.sin(ang), np.cos(ang)])
    return np.column_stack(cols)


def build_base_upper_forecasts(
    bottom_preds: pd.DataFrame,
    all_train: pd.DataFrame,
    hierarchy: HierarchySpec,
    h: int = 28,
    calendar: pd.DataFrame | None = None,
    bottom_promos: pd.DataFrame | None = None,
    resid_len: int = 240,
) -> Tuple[pd.DataFrame, Dict[str, np.ndarray]]:
    """Construct independent direct-fit upper-level forecasts using exogenous StateSpace-UCM.

    Uses aggregated promo fraction, store/average SNAP, holiday flags, and annual Fourier terms
    so MinT-shrink reconciles competitive upper forecasts against competitive bottom forecasts.
    Returns (base_all_forecasts_df, upper_residuals_dict).
    """
    from src.models.classical import fit_predict_ets, fit_predict_ucm

    cols_data: Dict[str, np.ndarray] = {}
    upper_resids: Dict[str, np.ndarray] = {}
    for bid in hierarchy.bottom_ids:
        cols_data[bid] = bottom_preds[bid].to_numpy(dtype=float)

    tr_dates = all_train.index
    fu_dates = bottom_preds.index
    is_closed_fut = calendar.loc[fu_dates, "is_closed"].to_numpy(dtype=int) if calendar is not None else None
    all_dates = tr_dates.append(fu_dates)

    # Map each upper node to its contributing bottom indices via S matrix
    S = hierarchy.S
    for lvl in ("total", "store", "category", "store_category"):
        for nid in hierarchy.levels[lvl]:
            row_idx = hierarchy.all_ids.index(nid)
            y_tr = all_train[nid].interpolate(method="time").bfill().ffill().to_numpy(dtype=float)
            if calendar is not None and bottom_promos is not None:
                weights = S[row_idx]
                p_all = bottom_promos.loc[all_dates, hierarchy.bottom_ids].to_numpy(dtype=float)
                p_node = (p_all @ weights) / max(float(weights.sum()), 1.0)
                ex_tr = _build_node_exog(tr_dates, calendar, p_node[: len(tr_dates)], tr_dates[0], nid)
                ex_fu = _build_node_exog(fu_dates, calendar, p_node[len(tr_dates) :], tr_dates[0], nid)
                res = fit_predict_ucm(y_tr, ex_tr, ex_fu, h=h, season=7, is_closed_future=is_closed_fut)
            else:
                res = fit_predict_ets(y_tr, h=h, season=7, is_closed_future=is_closed_fut)
            cols_data[nid] = res.mean
            upper_resids[nid] = res.residuals[-resid_len:]

    return pd.DataFrame(cols_data, index=fu_dates)[hierarchy.all_ids], upper_resids
