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


def build_base_upper_forecasts(
    bottom_preds: pd.DataFrame,
    all_train: pd.DataFrame,
    hierarchy: HierarchySpec,
    h: int = 28,
) -> pd.DataFrame:
    """Construct independent direct-fit upper-level forecasts (ETS/seasonal-naive blend) alongside bottom.

    Having genuinely independent upper-level base forecasts is what makes MinT reconciliation non-trivial!
    """
    from src.models.classical import fit_predict_ets

    cols_data: Dict[str, np.ndarray] = {}
    for bid in hierarchy.bottom_ids:
        cols_data[bid] = bottom_preds[bid].to_numpy(dtype=float)

    for lvl in ("total", "store", "category", "store_category"):
        for nid in hierarchy.levels[lvl]:
            y_tr = all_train[nid].interpolate(method="time").bfill().ffill().to_numpy(dtype=float)
            res = fit_predict_ets(y_tr, h=h, season=7)
            cols_data[nid] = res.mean

    return pd.DataFrame(cols_data, index=bottom_preds.index)[hierarchy.all_ids]
