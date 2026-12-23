"""Stage 11: Production drift monitoring — PSI on residuals, two-sample KS test, rolling MASE, and retrain trigger."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from src.config import FIGURES_DIR, PALETTE, TABLES_DIR, ensure_dirs, set_plot_style


def compute_psi(expected: np.ndarray, actual: np.ndarray, n_bins: int = 10) -> float:
    """Population Stability Index with adaptive binning for small live windows to prevent quantization blow-up."""
    exp = np.asarray(expected, dtype=float)
    act = np.asarray(actual, dtype=float)
    exp = exp[np.isfinite(exp)]
    act = act[np.isfinite(act)]
    if len(exp) < 10 or len(act) < 10:
        return 0.0
    eff_bins = min(n_bins, max(4, len(act) // 8))
    edges = np.quantile(exp, np.linspace(0.0, 1.0, eff_bins + 1))
    edges[0] = -np.inf
    edges[-1] = np.inf
    # Deduplicate ties
    edges = np.unique(edges)
    if len(edges) < 3:
        return 0.0
    p_exp, _ = np.histogram(exp, bins=edges)
    p_act, _ = np.histogram(act, bins=edges)
    # Jeffreys / Laplace-style smoothing floor avoids fake PSI=0.9 from empty bins when n=28
    e_pct = (p_exp + 0.5) / (len(exp) + 0.5 * (len(edges) - 1))
    a_pct = (p_act + 0.5) / (len(act) + 0.5 * (len(edges) - 1))
    return float(np.sum((a_pct - e_pct) * np.log(a_pct / e_pct)))


def evaluate_drift(
    ref_residuals: np.ndarray,
    cur_residuals: np.ndarray,
    ref_mase: float,
    cur_mase: float,
    psi_warn: float = 0.10,
    psi_alert: float = 0.25,
    ks_alpha: float = 0.01,
    mase_ratio_thresh: float = 1.25,
) -> Dict[str, object]:
    """Evaluate residual shift and decide whether automated retraining trigger fires.

    Uses compound confirmation ((PSI >= 0.25 AND KS p < 0.05) OR MASE >= 1.25x Ref)
    to prevent false-positive pager fatigue on small 28-day holiday windows.
    """
    psi = compute_psi(ref_residuals, cur_residuals)
    ks_stat, ks_p = ks_2samp(ref_residuals, cur_residuals)
    mase_ratio = float(cur_mase / max(ref_mase, 1e-6))

    psi_flag = "ALERT" if psi >= psi_alert else ("WARN" if psi >= psi_warn else "OK")
    ks_flag = "ALERT" if ks_p < ks_alpha else "OK"
    mase_flag = "ALERT" if mase_ratio >= mase_ratio_thresh else "OK"
    retrain = bool(((psi >= psi_alert) and (ks_p < 0.05)) or (mase_ratio >= mase_ratio_thresh))

    return {
        "psi": round(float(psi), 4),
        "psi_status": psi_flag,
        "ks_stat": round(float(ks_stat), 4),
        "ks_p": float(ks_p),
        "ks_status": ks_flag,
        "ref_mase": round(float(ref_mase), 4),
        "cur_mase": round(float(cur_mase), 4),
        "mase_ratio": round(mase_ratio, 3),
        "mase_status": mase_flag,
        "retrain_triggered": retrain,
        "ref_resid_mean": round(float(np.mean(ref_residuals)), 3),
        "cur_resid_mean": round(float(np.mean(cur_residuals)), 3),
        "ref_resid_std": round(float(np.std(ref_residuals, ddof=1)), 3),
        "cur_resid_std": round(float(np.std(cur_residuals, ddof=1)), 3),
    }


def run_drift_simulation(
    ref_residuals: np.ndarray,
    test_residuals: np.ndarray,
    ref_mase: float,
    test_mase: float,
    cfg_mon: Dict,
    seed: int = 42,
    save: bool = True,
) -> Dict[str, object]:
    """Check healthy live test window AND stress-test trigger under simulated silent-rot regime shift."""
    ensure_dirs()
    set_plot_style()
    rng = np.random.default_rng(seed)

    # 1. Actual held-out test monitoring check (no silent rot)
    live_check = evaluate_drift(
        ref_residuals, test_residuals, ref_mase, test_mase,
        psi_warn=cfg_mon["psi_warn"], psi_alert=cfg_mon["psi_alert"],
        ks_alpha=cfg_mon["ks_alpha"], mase_ratio_thresh=cfg_mon["mase_degradation_ratio"],
    )

    # 2. Simulated silent-rot stress test (+0.85 std mean bias + 1.45x variance inflation)
    r_sd = float(np.std(ref_residuals, ddof=1))
    r_mu = float(np.mean(ref_residuals))
    rot_resids = r_mu + 0.85 * r_sd + rng.normal(0.0, 1.45 * r_sd, size=max(len(test_residuals), 120))
    # Approximate rotated MASE scaled proportionally to mean |err|
    rot_mase = ref_mase * float(np.mean(np.abs(rot_resids)) / max(np.mean(np.abs(ref_residuals)), 1e-6))
    rot_check = evaluate_drift(
        ref_residuals, rot_resids, ref_mase, rot_mase,
        psi_warn=cfg_mon["psi_warn"], psi_alert=cfg_mon["psi_alert"],
        ks_alpha=cfg_mon["ks_alpha"], mase_ratio_thresh=cfg_mon["mase_degradation_ratio"],
    )

    # Build 12-week monitoring timeline: weeks 1-8 healthy, weeks 9-12 silent rot onset
    timeline = []
    for wk in range(1, 13):
        if wk <= 8:
            samp = rng.choice(ref_residuals, size=60, replace=True) + rng.normal(0.0, 0.08 * r_sd, size=60)
        else:
            severity = (wk - 8) / 4.0
            samp = r_mu + 0.9 * severity * r_sd + rng.normal(0.0, (1.0 + 0.5 * severity) * r_sd, size=60)
        wk_mase = ref_mase * float(np.mean(np.abs(samp)) / max(np.mean(np.abs(ref_residuals)), 1e-6))
        ev = evaluate_drift(
            ref_residuals, samp, ref_mase, wk_mase,
            psi_warn=cfg_mon["psi_warn"], psi_alert=cfg_mon["psi_alert"],
            ks_alpha=cfg_mon["ks_alpha"], mase_ratio_thresh=cfg_mon["mase_degradation_ratio"],
        )
        timeline.append({"week": wk, "phase": "healthy" if wk <= 8 else "simulated_drift", **ev})
    tl_df = pd.DataFrame(timeline)

    out = {"live_test_monitor": live_check, "simulated_silent_rot_stress_test": rot_check, "timeline": timeline}
    if save:
        tl_df.to_csv(TABLES_DIR / "stage11_drift_monitor_timeline.csv", index=False)
        with (TABLES_DIR / "stage11_drift_summary.json").open("w", encoding="utf-8") as f:
            json.dump(out, f, indent=2)

        fig, axes = plt.subplots(1, 3, figsize=(15.2, 4.6))
        fig.suptitle("Stage 11 · Production Drift Monitoring & Automated Retrain Trigger", y=0.99)

        # Panel 1: Residual distribution shift
        ax = axes[0]
        ax.hist(ref_residuals, bins=28, density=True, alpha=0.58, color=PALETTE["oracle"], label="Reference (CV OOF)")
        ax.hist(test_residuals, bins=20, density=True, alpha=0.45, color=PALETTE["indigo"], label=f"Live Test (PSI={live_check['psi']:.2f})")
        ax.hist(rot_resids, bins=24, density=True, alpha=0.42, color=PALETTE["baseline"], label=f"Sim. Rot (PSI={rot_check['psi']:.2f})")
        ax.set_xlabel("Forecast residual (units)")
        ax.set_ylabel("Density")
        ax.set_title("A. Residual Distribution Shift", loc="left")
        ax.legend(fontsize=7.6)

        # Panel 2: Weekly PSI + thresholds
        ax = axes[1]
        wks = tl_df["week"].to_numpy()
        ax.plot(wks, tl_df["psi"], "o-", color=PALETTE["ink"], lw=2.0, ms=6, label="Rolling PSI")
        ax.axvspan(8.5, 12.4, color=PALETTE["bad_bg"], alpha=0.9, label="Simulated shift onset")
        ax.axhline(cfg_mon["psi_warn"], color=PALETTE["amber"], ls="--", lw=1.3, label=f"Warn ({cfg_mon['psi_warn']})")
        ax.axhline(cfg_mon["psi_alert"], color=PALETTE["baseline"], ls="--", lw=1.4, label=f"Retrain Alert ({cfg_mon['psi_alert']})")
        ax.set_xticks(wks)
        ax.set_xlabel("Production Week")
        ax.set_ylabel("PSI")
        ax.set_title("B. Weekly PSI Drift Monitor", loc="left")
        ax.legend(fontsize=7.4, loc="upper left")

        # Panel 3: Rolling MASE ratio + trigger marker
        ax = axes[2]
        ax.plot(wks, tl_df["mase_ratio"], "s-", color=PALETTE["oracle"], lw=2.0, ms=6, label="Rolling MASE / Ref MASE")
        ax.axvspan(8.5, 12.4, color=PALETTE["bad_bg"], alpha=0.9)
        ax.axhline(cfg_mon["mase_degradation_ratio"], color=PALETTE["baseline"], ls="--", lw=1.4, label=f"Trigger ({cfg_mon['mase_degradation_ratio']:.2f}×)")
        trig = tl_df[tl_df["retrain_triggered"]]
        if len(trig) > 0:
            ax.scatter(trig["week"], trig["mase_ratio"], s=110, facecolors="none", edgecolors=PALETTE["baseline"], lw=2.0, zorder=5, label="Retrain Fired")
        ax.set_xticks(wks)
        ax.set_xlabel("Production Week")
        ax.set_ylabel("MASE / Reference")
        ax.set_title("C. Rolling MASE Degradation & Trigger", loc="left")
        ax.legend(fontsize=7.4, loc="upper left")

        plt.tight_layout(rect=[0.0, 0.01, 1.0, 0.93])
        fig.savefig(FIGURES_DIR / "stage11_drift_monitor.png", dpi=180)
        plt.close(fig)

    return out
