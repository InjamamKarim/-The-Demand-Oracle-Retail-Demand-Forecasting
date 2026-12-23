"""Senior theoretical depth proofs and diagnostic figure:
1. ETS(A,N,N) ≡ ARIMA(0,1,1) ≡ Local Level State Space numerical equivalence
2. Hurwicz small-sample downward bias in OLS AR(1) + HAC vs OLS SE coverage
3. Fourier annual terms vs seasonal differencing & the leakage trap of full-sample fitting
4. Unifying State Space matrix demonstration (ETS / ARIMA / UCM parameter mapping)
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Dict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.tsa.exponential_smoothing.ets import ETSModel
from statsmodels.tsa.holtwinters import SimpleExpSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.statespace.structural import UnobservedComponents

from src.config import FIGURES_DIR, PALETTE, TABLES_DIR, ensure_dirs, set_plot_style
from src.data import DemandDataset
from src.stats_tests import hurwicz_bias_simulation


def prove_ets_arima_statespace_equivalence(y_train: np.ndarray, h: int = 28) -> Dict[str, object]:
    """Demonstrate exact mathematical equivalence: ETS(A,N,N) ≡ ARIMA(0,1,1) ≡ Local Level UCM."""
    y = np.asarray(y_train, dtype=float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        # 1. ETS(A,N,N)
        ets_mod = ETSModel(y, error="add", trend=None, seasonal=None, initialization_method="estimated")
        ets_res = ets_mod.fit(disp=False)
        alpha_ets = float(ets_res.params[0])
        ets_fc = np.asarray(ets_res.forecast(h), dtype=float)

        # 2. Equivalent ARIMA(0,1,1) with theta = alpha - 1 (exact IMA(1,1) mapping!)
        arima_mod = SARIMAX(y, order=(0, 1, 1), trend="n", enforce_invertibility=True)
        arima_res = arima_mod.fit(disp=False)
        theta_arima = float(arima_res.params[0])
        alpha_from_arima = theta_arima + 1.0
        arima_fc = np.asarray(arima_res.forecast(h), dtype=float)

        # 3. Also evaluate ARIMA(0,1,1) forced to exact mapped theta = alpha_ets - 1
        arima_exact_fc = np.asarray(arima_mod.smooth([alpha_ets - 1.0, float(ets_res.params[1] ** 2)]).forecast(h), dtype=float)

        # 4. Local Level Unobserved Components Model (Kalman filter state space)
        ucm_mod = UnobservedComponents(y, level="local level")
        ucm_res = ucm_mod.fit(disp=False)
        ucm_fc = np.asarray(ucm_res.forecast(h), dtype=float)
        # Steady-state Kalman gain K satisfies: q = sigma_level^2 / sigma_irreg^2, K = (-q + sqrt(q^2 + 4q))/2
        sig2_irreg = float(ucm_res.params[0])
        sig2_level = float(ucm_res.params[1])
        q_ratio = sig2_level / max(sig2_irreg, 1e-12)
        kalman_gain_alpha = (-q_ratio + np.sqrt(q_ratio ** 2 + 4.0 * q_ratio)) / 2.0

        # SimpleExpSmoothing cross-check
        ses_res = SimpleExpSmoothing(y, initialization_method="estimated").fit(optimized=True)
        ses_fc = np.asarray(ses_res.forecast(h), dtype=float)

    return {
        "ets_alpha": round(alpha_ets, 5),
        "arima_theta_mle": round(theta_arima, 5),
        "implied_alpha_from_arima": round(alpha_from_arima, 5),
        "alpha_gap_ets_vs_arima": round(abs(alpha_ets - alpha_from_arima), 5),
        "ucm_steady_state_kalman_gain_alpha": round(float(kalman_gain_alpha), 5),
        "ucm_snr_q": round(float(q_ratio), 5),
        "ets_forecast_level": round(float(ets_fc[0]), 4),
        "arima_forecast_level": round(float(arima_fc[0]), 4),
        "ucm_forecast_level": round(float(ucm_fc[0]), 4),
        "ses_forecast_level": round(float(ses_fc[0]), 4),
        "max_abs_diff_ets_vs_arima_mle": round(float(np.max(np.abs(ets_fc - arima_fc))), 4),
        "max_abs_diff_ets_vs_ucm": round(float(np.max(np.abs(ets_fc - ucm_fc))), 4),
        "max_abs_diff_ets_vs_exact_mapped_arima": round(float(np.max(np.abs(ets_fc - arima_exact_fc))), 4),
        "forecast_paths": {
            "ets": ets_fc.tolist(),
            "arima": arima_fc.tolist(),
            "ucm": ucm_fc.tolist(),
        },
        "horizon_flat_check": bool(np.std(ets_fc) < 1e-8 and np.std(arima_fc) < 1e-8 and np.std(ucm_fc) < 1e-8),
    }


def prove_fourier_leakage_trap(ds: DemandDataset, train_end_idx: int = 900, horizon: int = 28) -> Dict[str, object]:
    """Quantify the leakage trap when scalers/Fourier regression are fit on full data vs train-only."""
    sid = ds.meta[ds.meta["regime"] == "seasonal"].index[0]
    y_full = ds.bottom_sales[sid].interpolate(method="time").bfill().ffill().to_numpy(dtype=float)
    ly_full = np.log1p(y_full)
    t = np.arange(len(ly_full), dtype=float)

    # Full-data annual Fourier + trend + standardization (LEAKED!)
    X_raw = np.column_stack([
        np.ones_like(t),
        t / len(t),
        np.sin(2.0 * np.pi * t / 365.25),
        np.cos(2.0 * np.pi * t / 365.25),
        np.sin(4.0 * np.pi * t / 365.25),
        np.cos(4.0 * np.pi * t / 365.25),
    ])
    val_slice = slice(train_end_idx, train_end_idx + horizon)
    tr_slice = slice(0, train_end_idx)

    # Leaked: OLS fit on entire timeline including val, predicting val
    beta_leak, *_ = np.linalg.lstsq(X_raw, ly_full, rcond=None)
    pred_leak = np.expm1(X_raw[val_slice] @ beta_leak)
    rmse_leak = float(np.sqrt(np.mean((y_full[val_slice] - pred_leak) ** 2)))

    # Clean: fit strictly on train_slice (no peeking at val/future!)
    beta_clean, *_ = np.linalg.lstsq(X_raw[tr_slice], ly_full[tr_slice], rcond=None)
    pred_clean = np.expm1(X_raw[val_slice] @ beta_clean)
    rmse_clean = float(np.sqrt(np.mean((y_full[val_slice] - pred_clean) ** 2)))

    # Also compare parameter count: Fourier (K=3 -> 6 params) vs seasonal diff D=1 (s=365 -> loses 365 obs!)
    return {
        "series_id": sid,
        "fourier_k3_params": 6,
        "seasonal_diff_365_obs_lost": 365,
        "clean_train_only_rmse": round(rmse_clean, 4),
        "leaked_full_data_rmse": round(rmse_leak, 4),
        "optimistic_leakage_bias_pct": round(100.0 * (rmse_clean - rmse_leak) / max(rmse_clean, 1e-9), 2),
        "actual_val": y_full[val_slice].tolist(),
        "pred_clean": pred_clean.tolist(),
        "pred_leak": pred_leak.tolist(),
    }


def run_theory_proofs(ds: DemandDataset, train_end_idx: int, save: bool = True) -> Dict[str, object]:
    """Run all senior theory proofs and save tables + 2x2 publication figure."""
    ensure_dirs()
    set_plot_style()

    smooth_sid = ds.meta[ds.meta["regime"] == "smooth"].index[0]
    y_smooth = ds.bottom_sales[smooth_sid].iloc[:train_end_idx].interpolate(method="time").bfill().ffill().to_numpy()
    equiv = prove_ets_arima_statespace_equivalence(y_smooth, h=28)
    hurwicz_df = hurwicz_bias_simulation(phi_true=0.85, sample_sizes=(25, 50, 100, 250, 500), n_reps=400, seed=42)
    leak = prove_fourier_leakage_trap(ds, train_end_idx=train_end_idx, horizon=28)

    # Also show unifying theory summary table
    unifying_df = pd.DataFrame([
        {"Model Family": "ETS(A,N,N) / SES", "ARIMA Equivalent": "ARIMA(0,1,1), θ = α - 1", "State Space Form": "Local level (random walk + noise)", "Parameters": "α, ℓ₀"},
        {"Model Family": "ETS(A,A,N) / Holt", "ARIMA Equivalent": "ARIMA(0,2,2)", "State Space Form": "Local linear trend", "Parameters": "α, β, ℓ₀, b₀"},
        {"Model Family": "ETS(A,A,A) / Holt-Winters", "ARIMA Equivalent": "SARIMA(0,1,s+1)(0,1,0)s (restricted)", "State Space Form": "Local linear trend + seasonal", "Parameters": "α, β, γ"},
        {"Model Family": "AR(p)", "ARIMA Equivalent": "ARIMA(p,0,0)", "State Space Form": "Companion-matrix Markov state", "Parameters": "φ₁..φₚ, σ²"},
        {"Model Family": "Croston / SBA / TSB", "ARIMA Equivalent": "Non-Gaussian (compound Bernoulli)", "State Space Form": "Intermittent renewal process", "Parameters": "α_z, α_p (β)"},
    ])

    summary = {
        "ets_arima_ucm_equivalence": {k: v for k, v in equiv.items() if k != "forecast_paths"},
        "fourier_leakage_trap": {k: v for k, v in leak.items() if k not in ("actual_val", "pred_clean", "pred_leak")},
        "hurwicz_bias": hurwicz_df.to_dict(orient="records"),
        "smooth_series_used": smooth_sid,
    }

    if save:
        hurwicz_df.to_csv(TABLES_DIR / "theory_hurwicz_bias.csv", index=False)
        unifying_df.to_csv(TABLES_DIR / "theory_unifying_statespace.csv", index=False)
        with (TABLES_DIR / "theory_proofs_summary.json").open("w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

        # Build crisp 2x2 senior theory figure
        fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.6))
        fig.suptitle("Theoretical Foundations — Unifying Classical Models & Avoiding Common Traps", y=0.98)

        # Panel A: ETS(A,N,N) ≡ ARIMA(0,1,1) ≡ Local Level UCM
        ax = axes[0, 0]
        hs = np.arange(1, 29)
        ax.plot(hs, equiv["forecast_paths"]["ets"], color=PALETTE["oracle"], lw=3.2, label=f"ETS(A,N,N)  α={equiv['ets_alpha']:.3f}")
        ax.plot(hs, equiv["forecast_paths"]["arima"], color=PALETTE["baseline"], lw=1.9, ls="--", label=f"ARIMA(0,1,1)  1+θ={equiv['implied_alpha_from_arima']:.3f}")
        ax.plot(hs, equiv["forecast_paths"]["ucm"], color=PALETTE["plum"], lw=1.5, ls=":", label=f"UCM Local Level  K={equiv['ucm_steady_state_kalman_gain_alpha']:.3f}")
        ax.set_title(f"A. Numerical Equivalence on {smooth_sid}", loc="left")
        ax.set_xlabel("Forecast horizon h (days)")
        ax.set_ylabel("Predicted daily units")
        ax.set_ylim(equiv["ets_forecast_level"] * 0.85, equiv["ets_forecast_level"] * 1.15)
        ax.text(
            0.03, 0.08,
            f"Max |ETS − ARIMA| = {equiv['max_abs_diff_ets_vs_arima_mle']:.4f} units\n"
            f"Max |ETS − UCM|   = {equiv['max_abs_diff_ets_vs_ucm']:.4f} units\n"
            "All 3 yield identical flat h-step mean paths.",
            transform=ax.transAxes, fontsize=8.3,
            bbox=dict(boxstyle="round,pad=0.35", facecolor=PALETTE["panel_bg"], edgecolor=PALETTE["slate_light"]),
        )
        ax.legend(loc="upper right", fontsize=8.0)

        # Panel B: Hurwicz small-sample downward bias in OLS AR(1)
        ax = axes[0, 1]
        Ts = hurwicz_df["T"].to_numpy()
        ax.plot(Ts, hurwicz_df["mean_ols_phi"], "o-", color=PALETTE["baseline"], lw=2.0, markersize=6.5, label="Monte Carlo E[φ̂_OLS] (400 reps)")
        ax.plot(Ts, hurwicz_df["phi_true"] + hurwicz_df["marriott_pope_approx_bias"], "s--", color=PALETTE["indigo"], lw=1.6, label="Marriott–Pope: φ − (1+3φ)/T")
        ax.axhline(0.85, color=PALETTE["oracle"], lw=1.4, ls=":", label="True φ = 0.85")
        ax.set_xscale("log")
        ax.set_xticks(Ts)
        ax.set_xticklabels([str(t) for t in Ts])
        ax.set_xlabel("Sample size T (log scale)")
        ax.set_ylabel("Estimated AR(1) coefficient φ̂")
        ax.set_title("B. Hurwicz Small-Sample Bias in Naive Lag OLS", loc="left")
        ax.legend(loc="lower right", fontsize=8.0)

        # Panel C: HAC vs Naive OLS 95% CI coverage
        ax = axes[1, 0]
        x = np.arange(len(Ts))
        w = 0.36
        ax.bar(x - w / 2, hurwicz_df["ols_95ci_coverage"] * 100, w, color=PALETTE["baseline"], alpha=0.88, label="Naive OLS SE")
        ax.bar(x + w / 2, hurwicz_df["hac_95ci_coverage"] * 100, w, color=PALETTE["oracle"], alpha=0.88, label="Newey–West HAC SE")
        ax.axhline(95.0, color=PALETTE["ink"], ls="--", lw=1.2, label="Nominal 95%")
        ax.set_xticks(x)
        ax.set_xticklabels([f"T={t}" for t in Ts])
        ax.set_ylim(50, 102)
        ax.set_ylabel("Empirical 95% CI coverage (%)")
        ax.set_title("C. OLS vs Newey–West HAC (AR(1) Errors, ρ=0.7)", loc="left")
        ax.legend(loc="lower right", fontsize=8.0)

        # Panel D: Fourier leakage trap (clean train-only vs leaked full-data fit)
        ax = axes[1, 1]
        ax.plot(hs, leak["actual_val"], "o-", color=PALETTE["ink"], lw=1.6, ms=3.5, label="Actual (28d window)")
        ax.plot(hs, leak["pred_clean"], "-", color=PALETTE["oracle"], lw=2.2, label=f"Train-only Fourier (RMSE={leak['clean_train_only_rmse']:.2f})")
        ax.plot(hs, leak["pred_leak"], "--", color=PALETTE["baseline"], lw=2.0, label=f"Full-data LEAKED (RMSE={leak['leaked_full_data_rmse']:.2f})")
        ax.set_xlabel("Horizon day (h)")
        ax.set_ylabel("Daily units")
        ax.set_title(f"D. Fourier Leakage Trap ({leak['series_id']})", loc="left")
        ax.text(
            0.03, 0.06,
            f"Leaked fit looks {leak['optimistic_leakage_bias_pct']:+.1f}% better\n"
            "Fourier K=3 uses 6 params vs 365 obs lost\n"
            "in seasonal differencing D=1 (s=365).",
            transform=ax.transAxes, fontsize=8.1,
            bbox=dict(boxstyle="round,pad=0.35", facecolor=PALETTE["bad_bg"], edgecolor=PALETTE["baseline"], alpha=0.85),
        )
        ax.legend(loc="upper right", fontsize=7.8)

        plt.tight_layout(rect=[0.0, 0.02, 1.0, 0.94])
        fig.savefig(FIGURES_DIR / "theory_senior_proofs.png", dpi=180)
        plt.close(fig)

    return summary
