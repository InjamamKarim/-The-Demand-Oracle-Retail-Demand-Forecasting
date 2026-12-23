"""Stage 8: Residual diagnostics — Ljung-Box, ARCH-LM, residual ACF, CUSUM stability, and MA-of-residuals noise check."""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.graphics.tsaplots import plot_acf
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch

from src.config import FIGURES_DIR, PALETTE, TABLES_DIR, ensure_dirs, set_plot_style


def cusum_stability(resid: np.ndarray) -> Dict[str, object]:
    """Brown-Durbin-Evans style cumulative-sum stability statistic on standardized residuals."""
    r = np.asarray(resid, dtype=float)
    r = r[np.isfinite(r)]
    n = len(r)
    if n < 20:
        return {"cusum_max_abs": np.nan, "cusum_crit_95": 1.36, "stable_95": True, "path": np.array([]), "band": 1.36}
    rc = r - np.mean(r)
    sd = float(np.std(rc, ddof=1)) + 1e-9
    path = np.cumsum(rc) / (sd * np.sqrt(n))
    max_abs = float(np.max(np.abs(path)))
    # Approximate 5% Brownian-bridge / Wiener-process critical bound (~1.36 for bridge, ~1.96 endpoints; use KS/bridge 1.36 on centered cusum)
    crit = 1.36
    return {
        "cusum_max_abs": round(max_abs, 3),
        "cusum_crit_95": crit,
        "stable_95": bool(max_abs <= crit),
        "path": path,
        "band": crit,
    }


def diagnose_residuals(model_name: str, series_id: str, resid: np.ndarray) -> Dict[str, object]:
    """Compute full diagnostic battery for one model's residuals."""
    r = np.asarray(resid, dtype=float)
    r = r[np.isfinite(r)]
    if len(r) < 35:
        return {"model": model_name, "series_id": series_id, "n_resid": len(r)}

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lb = acorr_ljungbox(r, lags=[7, 14, 28], return_df=True)
        try:
            arch_stat, arch_p, _, _ = het_arch(r, nlags=7)
        except Exception:
            arch_stat, arch_p = np.nan, np.nan

    cu = cusum_stability(r)
    # Senior twist (01 MA): 7-day moving average of residuals should fluctuate near zero noise!
    ma7_r = pd.Series(r).rolling(7).mean().dropna().to_numpy()
    ma7_ratio = float(np.std(ma7_r) / (np.std(r) / np.sqrt(7.0) + 1e-9))  # ≈ 1.0 under white noise!

    return {
        "model": model_name,
        "series_id": series_id,
        "n_resid": int(len(r)),
        "resid_mean": round(float(np.mean(r)), 4),
        "resid_std": round(float(np.std(r, ddof=1)), 4),
        "lb_p_lag7": round(float(lb.loc[7, "lb_pvalue"]), 4),
        "lb_p_lag14": round(float(lb.loc[14, "lb_pvalue"]), 4),
        "lb_p_lag28": round(float(lb.loc[28, "lb_pvalue"]), 4),
        "arch_lm_stat": round(float(arch_stat), 3) if np.isfinite(arch_stat) else np.nan,
        "arch_lm_p": round(float(arch_p), 4) if np.isfinite(arch_p) else np.nan,
        "cusum_max_abs": cu["cusum_max_abs"],
        "cusum_stable_95": cu["stable_95"],
        "ma7_white_noise_ratio": round(ma7_ratio, 3),  # 1.0 = pure white noise; >1.4 = unmodeled signal!
    }


def make_diagnostic_figure(
    model_resids: Dict[str, np.ndarray],
    series_id: str,
    title_tag: str,
    out_path: Path,
) -> Path:
    """Create 4-panel residual diagnostic figure per model family (Time + MA-7, ACF, Histogram/QQ, CUSUM)."""
    ensure_dirs()
    set_plot_style()
    models = list(model_resids.keys())
    n_m = len(models)
    fig, axes = plt.subplots(n_m, 4, figsize=(15.5, 3.1 * n_m))
    if n_m == 1:
        axes = axes[None, :]
    fig.suptitle(f"Stage 8 · Residual Diagnostics — {title_tag} (Series: {series_id})", y=0.992)

    for row, mname in enumerate(models):
        r = np.asarray(model_resids[mname], dtype=float)
        r = r[np.isfinite(r)]
        if len(r) > 300:
            r_plot = r[-300:]
        else:
            r_plot = r
        diag = diagnose_residuals(mname, series_id, r)
        cu = cusum_stability(r)

        # Col 1: Residuals + MA-7 noise diagnostic
        ax = axes[row, 0]
        ax.plot(r_plot, color=PALETTE["slate"], lw=0.6, alpha=0.65, label="Residual e_t")
        ma7 = pd.Series(r_plot).rolling(7).mean().to_numpy()
        ax.plot(ma7, color=PALETTE["baseline"], lw=1.4, label=f"MA-7 (ratio={diag.get('ma7_white_noise_ratio', np.nan):.2f})")
        ax.axhline(0.0, color=PALETTE["ink"], lw=0.8, ls=":")
        ax.set_ylabel(mname, fontweight="bold", color=PALETTE["ink"])
        if row == 0:
            ax.set_title("Residuals & MA-7 Noise Check", loc="left", fontsize=9.8)
        ax.legend(loc="upper right", fontsize=7.0)

        # Col 2: Residual ACF
        ax = axes[row, 1]
        plot_acf(r, lags=28, ax=ax, color=PALETTE["oracle"], vlines_kwargs={"color": PALETTE["oracle"], "lw": 1.0}, title="", zero=False)
        ax.set_ylim(-0.35, 0.55)
        ax.text(
            0.97, 0.92,
            f"LB(7) p={diag.get('lb_p_lag7', np.nan):.3f}\nLB(28) p={diag.get('lb_p_lag28', np.nan):.3f}",
            transform=ax.transAxes, ha="right", va="top", fontsize=7.3,
            bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor=PALETTE["grid"]),
        )
        if row == 0:
            ax.set_title("Residual ACF (Ljung–Box Test)", loc="left", fontsize=9.8)

        # Col 3: Distribution & ARCH-LM
        ax = axes[row, 2]
        ax.hist(r, bins=26, density=True, color=PALETTE["indigo"], alpha=0.72, edgecolor="white")
        mu, sd = float(np.mean(r)), float(np.std(r, ddof=1)) + 1e-9
        xs = np.linspace(mu - 3.5 * sd, mu + 3.5 * sd, 120)
        pdf = (1.0 / (sd * np.sqrt(2.0 * np.pi))) * np.exp(-0.5 * ((xs - mu) / sd) ** 2)
        ax.plot(xs, pdf, color=PALETTE["baseline"], lw=1.4, label="Normal ref")
        ax.text(
            0.97, 0.92,
            f"ARCH-LM p={diag.get('arch_lm_p', np.nan):.3f}\nμ={mu:.2f}, σ={sd:.2f}",
            transform=ax.transAxes, ha="right", va="top", fontsize=7.3,
            bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor=PALETTE["grid"]),
        )
        if row == 0:
            ax.set_title("Distribution & ARCH-LM Test", loc="left", fontsize=9.8)

        # Col 4: CUSUM Stability
        ax = axes[row, 3]
        if len(cu["path"]) > 0:
            ax.plot(cu["path"], color=PALETTE["oracle"] if cu["stable_95"] else PALETTE["baseline"], lw=1.5)
            ax.axhline(cu["band"], color=PALETTE["baseline"], ls="--", lw=1.0, label="95% bound (±1.36)")
            ax.axhline(-cu["band"], color=PALETTE["baseline"], ls="--", lw=1.0)
            ax.axhline(0.0, color=PALETTE["ink"], ls=":", lw=0.7)
            status = "STABLE" if cu["stable_95"] else "DRIFT FLAG"
            ax.text(0.04, 0.92, f"CUSUM max={cu['cusum_max_abs']:.2f} ({status})", transform=ax.transAxes, va="top", fontsize=7.3, fontweight="bold")
        if row == 0:
            ax.set_title("CUSUM Structural Stability", loc="left", fontsize=9.8)

    plt.tight_layout(rect=[0.0, 0.01, 1.0, 0.96])
    fig.savefig(out_path, dpi=170)
    plt.close(fig)
    return out_path


def save_diagnostics_table(rows: List[Dict[str, object]]) -> pd.DataFrame:
    ensure_dirs()
    df = pd.DataFrame(rows)
    df.to_csv(TABLES_DIR / "stage8_residual_diagnostics.csv", index=False)
    return df
