"""Statistical significance tests: Diebold-Mariano (HLN + Newey-West HAC), BH-FDR, and Hurwicz bias analysis."""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import t as student_t


def _newey_west_variance(d: np.ndarray, max_lag: int) -> float:
    """Bartlett-kernel Newey-West HAC long-run variance estimator for mean of series d."""
    d = np.asarray(d, dtype=float)
    n = len(d)
    dc = d - np.mean(d)
    gamma0 = float(np.dot(dc, dc) / n)
    var = gamma0
    for k in range(1, min(max_lag, n - 1) + 1):
        w = 1.0 - k / (max_lag + 1.0)
        gammak = float(np.dot(dc[k:], dc[:-k]) / n)
        var += 2.0 * w * gammak
    return max(var, 1e-12)


def diebold_mariano_test(
    e_model: np.ndarray,
    e_bench: np.ndarray,
    h: int = 28,
    loss: str = "abs",
) -> Dict[str, float]:
    """Two-sided and one-sided Diebold-Mariano test with HLN small-sample correction.

    H0: E[L(e_model) - L(e_bench)] = 0.
    Negative DM statistic means `model` has LOWER loss than `bench`.
    """
    em = np.asarray(e_model, dtype=float)
    eb = np.asarray(e_bench, dtype=float)
    if loss == "sq":
        d = em ** 2 - eb ** 2
    else:
        d = np.abs(em) - np.abs(eb)

    d = d[np.isfinite(d)]
    n = len(d)
    if n < 5 or np.std(d) < 1e-12:
        return {"dm_stat": 0.0, "p_two_sided": 1.0, "p_model_better": 0.5, "mean_loss_diff": float(np.mean(d)) if n else 0.0}

    # For multi-step rolling forecasts use h-1; cap lag to avoid degenerate variance in short series
    max_lag = min(max(h - 1, 1), max(int(np.floor(n ** (1.0 / 3.0))) * 2, 1), n // 3)
    lrv = _newey_west_variance(d, max_lag=max_lag)
    se = np.sqrt(lrv / n)
    dm_raw = float(np.mean(d) / se)

    # Harvey-Leybourne-Newbold (1997) adjustment factor
    h_eff = min(h, n // 2)
    hln_factor = np.sqrt(max((n + 1.0 - 2.0 * h_eff + h_eff * (h_eff - 1.0) / n) / n, 1e-6)) * np.sqrt(n)
    dm_hln = dm_raw * (hln_factor / np.sqrt(n))
    df = max(n - 1, 1)
    p_two = float(2.0 * student_t.sf(np.abs(dm_hln), df=df))
    p_better = float(student_t.cdf(dm_hln, df=df))  # P(T <= dm_hln); small when model beats bench
    return {
        "dm_stat": round(dm_hln, 4),
        "p_two_sided": float(p_two),
        "p_model_better": float(p_better),
        "mean_loss_diff": round(float(np.mean(d)), 5),
        "n_obs": int(n),
    }


def benjamini_hochberg(p_values: np.ndarray) -> np.ndarray:
    """Compute Benjamini-Hochberg FDR-adjusted q-values."""
    p = np.asarray(p_values, dtype=float)
    n = len(p)
    order = np.argsort(p)
    ranked = p[order]
    q = ranked * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.clip(q, 0.0, 1.0)
    out = np.empty_like(q)
    out[order] = q
    return out


def ar_ols_vs_hac(y: np.ndarray, p: int = 7) -> pd.DataFrame:
    """Compare AR(p) OLS standard errors against Newey-West HAC standard errors on residuals."""
    y = np.asarray(y, dtype=float)
    y = y - np.mean(y)
    n = len(y) - p
    X = np.column_stack([np.ones(n)] + [y[p - k : len(y) - k] for k in range(1, p + 1)])
    target = y[p:]
    res_ols = sm.OLS(target, X).fit()
    res_hac = sm.OLS(target, X).fit(cov_type="HAC", cov_kwds={"maxlags": max(p, 7)})

    names = ["const"] + [f"lag_{k}" for k in range(1, p + 1)]
    rows = []
    for i, nm in enumerate(names):
        rows.append({
            "term": nm,
            "coef": round(float(res_ols.params[i]), 4),
            "se_ols": round(float(res_ols.bse[i]), 4),
            "se_hac": round(float(res_hac.bse[i]), 4),
            "se_ratio_hac_to_ols": round(float(res_hac.bse[i] / max(res_ols.bse[i], 1e-12)), 3),
            "p_ols": round(float(res_ols.pvalues[i]), 4),
            "p_hac": round(float(res_hac.pvalues[i]), 4),
        })
    return pd.DataFrame(rows)


def hurwicz_bias_simulation(
    phi_true: float = 0.85,
    sample_sizes: Tuple[int, ...] = (25, 50, 100, 250, 500),
    n_reps: int = 400,
    seed: int = 42,
) -> pd.DataFrame:
    """Monte Carlo proof of:
    1. Hurwicz (1950) / Marriott-Pope downward bias in AR(1) OLS: E[phi_hat] ≈ phi - (1 + 3*phi)/T.
    2. OLS vs Newey-West HAC 95% CI coverage in a time-series regression with AR(1) autocorrelated errors
       (u_t = 0.7 u_{t-1} + e_t), where naive OLS SEs severely under-cover while HAC restores validity!
    """
    rng = np.random.default_rng(seed)
    rows = []
    rho_err = 0.70
    beta_true = 1.0
    for T in sample_sizes:
        phis = np.empty(n_reps)
        ols_covers = 0
        hac_covers = 0
        for r_idx in range(n_reps):
            # Panel B: Pure AR(1) for Hurwicz bias
            eps = rng.normal(0.0, 1.0, size=T + 100)
            y = np.zeros(T + 100)
            for t in range(1, T + 100):
                y[t] = phi_true * y[t - 1] + eps[t]
            ys = y[100:]
            ols_ar = sm.OLS(ys[1:], sm.add_constant(ys[:-1])).fit()
            phis[r_idx] = ols_ar.params[1]

            # Panel C: Regression y_t = beta * x_t + u_t with persistent x_t and AR(1) error u_t
            ex = rng.normal(0.0, 1.0, size=T + 50)
            eu = rng.normal(0.0, 1.0, size=T + 50)
            x = np.zeros(T + 50)
            u = np.zeros(T + 50)
            for t in range(1, T + 50):
                x[t] = 0.70 * x[t - 1] + ex[t]
                u[t] = rho_err * u[t - 1] + eu[t]
            xs = x[50:]
            yr = beta_true * xs + u[50:]
            X_r = sm.add_constant(xs)
            r_ols = sm.OLS(yr, X_r).fit()
            r_hac = sm.OLS(yr, X_r).fit(cov_type="HAC", cov_kwds={"maxlags": max(int(4 * (T / 100.0) ** (2.0 / 9.0)), 3)})
            if abs(r_ols.params[1] - beta_true) <= 1.96 * r_ols.bse[1]:
                ols_covers += 1
            if abs(r_hac.params[1] - beta_true) <= 1.96 * r_hac.bse[1]:
                hac_covers += 1
        emp_mean = float(np.mean(phis))
        emp_bias = emp_mean - phi_true
        theoretical_bias = -(1.0 + 3.0 * phi_true) / T
        rows.append({
            "T": T,
            "phi_true": phi_true,
            "mean_ols_phi": round(emp_mean, 4),
            "empirical_bias": round(emp_bias, 4),
            "marriott_pope_approx_bias": round(theoretical_bias, 4),
            "ols_95ci_coverage": round(ols_covers / n_reps, 3),
            "hac_95ci_coverage": round(hac_covers / n_reps, 3),
        })
    return pd.DataFrame(rows)
