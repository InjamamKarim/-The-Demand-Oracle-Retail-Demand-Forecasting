"""Reporting & storytelling deliverables: scorecard figure, MinT/conformal figure,
architecture diagram, 1-page Before/After executive PDF, and interactive Plotly dashboard.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import DASHBOARD_DIR, FIGURES_DIR, PALETTE, REPORTS_DIR, ensure_dirs, set_plot_style
from src.data import DemandDataset


def make_scorecard_figure(
    cv_summary: pd.DataFrame,
    test_df: pd.DataFrame,
    regime_df: pd.DataFrame,
    headline: Dict[str, object],
) -> Path:
    """Create Stage 10 model ladder + regime specialization heatmap figure."""
    ensure_dirs()
    set_plot_style()
    out = FIGURES_DIR / "stage10_final_scorecard.png"

    fig = plt.figure(figsize=(15.5, 6.2))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.12, 1.0], wspace=0.28, left=0.14, right=0.92, top=0.85, bottom=0.21)
    fig.suptitle("Stage 9–10 · Model Ladder Scorecard — Hierarchical WRMSSE & Regime Specialization", y=0.96)

    # Left: Test vs CV WRMSSE horizontal bars
    ax = fig.add_subplot(gs[0, 0])
    plot_df = test_df.copy()
    plot_df = plot_df.merge(cv_summary[["model", "wrmsse_mean"]], on="model", how="left")
    plot_df = plot_df.sort_values("wrmsse", ascending=False).reset_index(drop=True)
    y_pos = np.arange(len(plot_df))
    colors = [
        PALETTE["oracle"] if "Oracle" in m else (
            PALETTE["baseline"] if m in ("SeasonalNaive", "MA-7", "MA-28") else (
                PALETTE["indigo"] if m in (headline["ml_backend"], "StateSpace-UCM", "SARIMA") else PALETTE["slate"]
            )
        )
        for m in plot_df["model"]
    ]
    ax.barh(y_pos, plot_df["wrmsse"], color=colors, alpha=0.88, height=0.68, label="Final 28d Test WRMSSE")
    ax.scatter(plot_df["wrmsse_mean"], y_pos, color=PALETTE["ink"], s=28, zorder=5, marker="D", label="4-Fold CV Mean WRMSSE")
    ax.axvline(float(headline["test_snaive_wrmsse"]), color=PALETTE["baseline"], ls="--", lw=1.2, alpha=0.85, label=f"Seasonal Naive ({headline['test_snaive_wrmsse']:.3f})")
    ax.axvline(0.52, color=PALETTE["amber"], ls=":", lw=1.3, label="External M5 Winner (~0.52)")
    for i, val in enumerate(plot_df["wrmsse"]):
        cv_v = plot_df.loc[i, "wrmsse_mean"]
        anchor = max(val, cv_v) if np.isfinite(cv_v) else val
        ax.text(anchor + 0.035, i, f"{val:.3f}", va="center", fontsize=7.6, color=PALETTE["ink"], fontweight="bold" if "Oracle" in plot_df.loc[i, "model"] else "normal")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(plot_df["model"], fontsize=8.4)
    ax.set_xlabel("WRMSSE (lower is better; hierarchical dollar-weighted)")
    ax.set_title("A. One-Shot Test & 4-Fold CV WRMSSE Across Full Model Ladder", loc="left", fontsize=10.2)
    ax.set_xlim(0, max(plot_df["wrmsse"].max(), 1.1) * 1.18)
    ax.legend(loc="upper center", bbox_to_anchor=(0.48, -0.16), ncol=2, fontsize=7.5)

    # Right: Regime × Model MASE heatmap (from 4-fold CV)
    ax2 = fig.add_subplot(gs[0, 1])
    piv = regime_df.pivot(index="model", columns="regime", values="mase")
    order_m = [m for m in plot_df["model"].tolist()[::-1] if m in piv.index]
    piv = piv.loc[order_m, ["smooth", "seasonal", "promo_spiky", "intermittent"]]
    vmax = min(float(np.nanpercentile(piv.values, 92)), 2.2)
    im = ax2.imshow(piv.values, aspect="auto", cmap="RdYlGn_r", vmin=0.45, vmax=vmax)
    ax2.set_yticks(range(len(piv.index)))
    ax2.set_yticklabels(piv.index, fontsize=8.2)
    ax2.set_xticks(range(4))
    ax2.set_xticklabels(["Smooth", "Seasonal", "Promo Spiky", "Intermittent"], fontsize=8.8)
    ax2.grid(False)
    for r in range(piv.shape[0]):
        for c in range(piv.shape[1]):
            v = piv.values[r, c]
            ax2.text(c, r, f"{v:.2f}", ha="center", va="center", fontsize=7.6, color=PALETTE["ink"], fontweight="bold" if v == np.nanmin(piv.values[:, c]) else "normal")
    cb = fig.colorbar(im, ax=ax2, fraction=0.045, pad=0.03)
    cb.set_label("4-Fold CV MASE (lower is better)", fontsize=8.0)
    ax2.set_title("B. Why Cluster Routing Matters — CV MASE by Demand Regime", loc="left", fontsize=10.2)

    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def make_recon_conformal_figure(recon_df: pd.DataFrame, conformal_df: pd.DataFrame, sku_dm: pd.DataFrame) -> Path:
    """Create 3-panel figure: MinT reconciliation, conformal coverage calibration, and per-SKU DM significance."""
    ensure_dirs()
    set_plot_style()
    out = FIGURES_DIR / "stage11_reconciliation_and_conformal.png"

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8))
    fig.suptitle("Advanced Production Techniques — MinT Reconciliation, Conformal Intervals & DM Significance", y=0.985)

    # Panel A: MinT reconciliation WRMSSE
    ax = axes[0]
    cols = [PALETTE["slate"], PALETTE["indigo"], PALETTE["amber"], PALETTE["oracle"]]
    bars = ax.bar(range(len(recon_df)), recon_df["wrmsse"], color=cols[: len(recon_df)], alpha=0.88, width=0.58)
    for i, row in recon_df.iterrows():
        err_txt = "incoh." if row["max_coherence_error"] > 1e-4 else "coh."
        ax.text(i, row["wrmsse"] + 0.008, f"{row['wrmsse']:.3f}\n({err_txt})", ha="center", va="bottom", fontsize=7.6)
    ax.set_xticks(range(len(recon_df)))
    ax.set_xticklabels(recon_df["method"], rotation=15, ha="right", fontsize=8.0)
    ax.set_ylabel("Final Test WRMSSE")
    ax.set_ylim(0, recon_df["wrmsse"].max() * 1.24)
    ax.set_title("A. Hierarchical Reconciliation (52 Nodes)", loc="left", fontsize=10.0)

    # Panel B: Conformal coverage (80% & 95%)
    ax = axes[1]
    x = np.arange(len(conformal_df))
    w = 0.34
    ax.bar(x - w / 2, conformal_df["cov_80"] * 100, w, color=PALETTE["oracle"], alpha=0.88, label="80% Empirical")
    ax.bar(x + w / 2, conformal_df["cov_95"] * 100, w, color=PALETTE["indigo"], alpha=0.88, label="95% Empirical")
    ax.axhline(80.0, color=PALETTE["oracle"], ls="--", lw=1.1, alpha=0.8)
    ax.axhline(95.0, color=PALETTE["indigo"], ls=":", lw=1.2, alpha=0.8)
    for i, row in conformal_df.iterrows():
        ax.text(i - w / 2, row["cov_80"] * 100 + 1.2, f"{row['cov_80']*100:.0f}%", ha="center", fontsize=7.4)
        ax.text(i + w / 2, row["cov_95"] * 100 + 1.2, f"{row['cov_95']*100:.0f}%", ha="center", fontsize=7.4)
    ax.set_xticks(x)
    ax.set_xticklabels(["Raw\nUncalibrated", "Split Conformal\n(Normalized)", "CQR\n(Asymmetric)"], fontsize=8.0)
    ax.set_ylim(0, 112)
    ax.set_ylabel("Empirical Coverage (%)")
    ax.set_title("B. Finite-Sample Coverage on Test Set", loc="left", fontsize=10.0)
    ax.legend(loc="lower right", fontsize=7.5)

    # Panel C: Per-SKU MAE reduction distribution vs Seasonal Naive (colored by BH-FDR q<0.05)
    ax = axes[2]
    s_sorted = sku_dm.sort_values("mae_reduction_pct", ascending=True).reset_index(drop=True)
    bar_cols = [
        PALETTE["oracle"] if r["sig_fdr_05"] and r["mae_reduction_pct"] > 0 else (
            PALETTE["oracle_light"] if r["mae_reduction_pct"] > 0 else PALETTE["baseline"]
        )
        for _, r in s_sorted.iterrows()
    ]
    ax.barh(range(len(s_sorted)), s_sorted["mae_reduction_pct"], color=bar_cols, height=0.8, alpha=0.88)
    ax.axvline(0.0, color=PALETTE["ink"], lw=1.0)
    win_pct = 100.0 * float(s_sorted["beats_snaive"].mean())
    sig_pct = 100.0 * float(s_sorted["sig_fdr_05"].mean())
    ax.set_xlabel("MAE Reduction vs Seasonal Naive (%) [4-Fold CV]")
    ax.set_ylabel(f"{len(sku_dm)} SKU×Store Series (sorted)")
    ax.set_yticks([])
    ax.text(
        0.03, 0.94,
        f"Wins: {win_pct:.1f}% of SKUs\nBH-FDR q<0.05: {sig_pct:.1f}%",
        transform=ax.transAxes, va="top", fontsize=7.9,
        bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor=PALETTE["slate_light"]),
    )
    ax.set_title("C. Per-SKU Diebold–Mariano Win Profile", loc="left", fontsize=10.0)

    plt.tight_layout(rect=[0.0, 0.01, 1.0, 0.93])
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def make_architecture_diagram(out_path: Path | None = None) -> Path:
    """Create crisp vector-styled production architecture diagram PNG."""
    ensure_dirs()
    save_path = out_path or (FIGURES_DIR / "stage11_architecture_diagram.png")
    fig, ax = plt.subplots(figsize=(15.0, 5.8))
    fig.patch.set_facecolor(PALETTE["bg"])
    ax.set_facecolor(PALETTE["bg"])
    ax.set_xlim(0, 15.0)
    ax.set_ylim(0, 5.8)
    ax.axis("off")

    ax.text(0.4, 5.32, "Stage 11 · Production Forecasting & Monitoring Architecture", fontsize=14, fontweight="bold", color=PALETTE["ink"])
    ax.text(0.4, 4.97, "Monthly scheduled retraining + continuous residual drift guardrails (PSI, KS test, rolling MASE)", fontsize=9.2, color=PALETTE["slate"])

    def draw_box(x, y, w, h, title, body, fc, ec, title_color="white", header_h=0.52):
        rect = mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.14", facecolor="#FFFFFF", edgecolor=ec, linewidth=1.4)
        ax.add_patch(rect)
        hdr = mpatches.FancyBboxPatch((x, y + h - header_h), w, header_h, boxstyle="round,pad=0.06,rounding_size=0.10", facecolor=fc, edgecolor=ec, linewidth=1.0)
        ax.add_patch(hdr)
        ax.text(x + w / 2, y + h - header_h / 2, title, ha="center", va="center", fontsize=8.4, fontweight="bold", color=title_color)
        ax.text(x + w / 2, y + (h - header_h) / 2, body, ha="center", va="center", fontsize=7.3, color=PALETTE["ink"], linespacing=1.4)

    def arrow(x1, y1, x2, y2, color=PALETTE["slate"], ls="-", lw=1.4):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>,head_width=0.22,head_length=0.35", color=color, lw=lw, linestyle=ls))

    # Main forward pipeline (top row)
    draw_box(0.4, 2.75, 2.05, 1.90, "1. INGEST & AUDIT", "POS Sales + Prices\nPromo & Holiday Cal\nTimestamp Checks\nOutage vs Closure\nSBC ADI / CV² Map", PALETTE["ink"], PALETTE["ink"])
    draw_box(2.85, 2.75, 2.15, 1.90, "2. TRAIN-ONLY PREP", "Kalman Smoother\n(POS outage impute)\nlog1p + Bias Corr.\nAnnual Fourier (K=3)\nDemand Clustering", PALETTE["indigo"], PALETTE["indigo"])
    draw_box(5.4, 2.75, 2.50, 1.90, "3. MODEL ROUTER", "Smooth: UCM/ETS/ML\nSeasonal: UCM/SARIMA\nPromo: GBDT/SARIMAX\nIntermittent:\nTSB / SBA / Croston", PALETTE["oracle"], PALETTE["oracle"])
    draw_box(8.3, 2.75, 2.15, 1.90, "4. RECONCILE", "MinT-Shrink (λ)\nTotal → Store → Cat\n→ Store×Cat → SKU\nNon-negative clip\nCoherence |err|<1e-10", PALETTE["oracle"], PALETTE["oracle"])
    draw_box(10.85, 2.75, 1.90, 1.90, "5. CONFORMAL", "Last-Year Rolling\nResidual Calibration\nSplit Conformal / CQR\n80% & 95% Bands\nFinite-Sample Valid", PALETTE["plum"], PALETTE["plum"])
    draw_box(13.15, 2.75, 1.50, 1.90, "6. SERVE", "Newsvendor\nOrder Qty (q=0.80)\nREST / Parquet\nPlotly Ops UI\nExec PDF Brief", PALETTE["ink"], PALETTE["ink"])

    arrow(2.51, 3.70, 2.79, 3.70)
    arrow(5.06, 3.70, 5.34, 3.70)
    arrow(7.96, 3.70, 8.24, 3.70)
    arrow(10.51, 3.70, 10.79, 3.70)
    arrow(12.81, 3.70, 13.09, 3.70)

    # Bottom monitoring & feedback loop (generous vertical gutter -> zero line crossings!)
    draw_box(3.2, 0.30, 3.7, 1.32, "DRIFT & QUALITY MONITOR", "Adaptive Weekly PSI (≥0.10 Warn / ≥0.25 Alert)\n2-Sample KS Test (p < 0.01)\nRolling MASE Ratio (≥1.25× Ref)\nCompound Trigger Prevents Pager Fatigue", PALETTE["baseline"], PALETTE["baseline"], header_h=0.44)
    draw_box(8.2, 0.30, 3.7, 1.32, "RETRAINING ORCHESTRATOR", "Scheduled Monthly Retrain (Cron/Airflow)\nOR Event-Driven Trigger on Drift Alert\nShadow Model DM Test Gate (p < 0.05)\nZero-Downtime Promotion", PALETTE["amber"], PALETTE["amber"], header_h=0.44)

    # Feedback path routed cleanly along right side -> bottom gutter below boxes or outer channel!
    ax.plot([13.9, 13.9, 12.25, 12.25], [2.68, 2.02, 2.02, 0.96], color=PALETTE["baseline"], lw=1.3, ls="--")
    ax.plot([12.25, 12.25, 7.60, 7.60, 7.00], [0.96, 0.12, 0.12, 0.96, 0.96], color=PALETTE["baseline"], lw=1.3, ls="--")
    arrow(7.05, 0.96, 6.96, 0.96, color=PALETTE["baseline"], ls="--")
    ax.text(13.08, 2.13, "Realized actuals\n→ residuals", fontsize=7.0, color=PALETTE["baseline"], ha="center", va="bottom", style="italic")

    arrow(6.98, 0.96, 8.14, 0.96, color=PALETTE["amber"])
    ax.plot([10.05, 10.05, 1.42, 1.42], [1.69, 2.24, 2.24, 2.62], color=PALETTE["amber"], lw=1.35, ls="--")
    arrow(1.42, 2.58, 1.42, 2.69, color=PALETTE["amber"], ls="--")
    ax.text(5.75, 2.31, "Automated Retrain & Recalibration Trigger (Monthly or Drift Breach)", fontsize=7.6, color=PALETTE["amber"], ha="center", fontweight="bold")

    fig.savefig(save_path, dpi=180)
    plt.close(fig)
    return save_path


def make_before_after_pdf(
    ds: DemandDataset,
    headline: Dict[str, object],
    last_quarter_df: pd.DataFrame,
    drift_summary: Dict[str, object],
    out_path: Path | None = None,
) -> Path:
    """Deliverable 1.6: One-page executive 'Before / After' PDF with real measured pipeline numbers."""
    import textwrap

    ensure_dirs()
    set_plot_style()
    plt.rcParams["text.parse_math"] = False
    save_path = out_path or (REPORTS_DIR / "before_after_executive_brief.pdf")

    fig = plt.figure(figsize=(11.0, 8.5))  # US Letter landscape — crisp single page!
    fig.patch.set_facecolor("#FFFFFF")

    # Top accent bar + title
    ax_hdr = fig.add_axes([0.0, 0.885, 1.0, 0.115])
    ax_hdr.set_xlim(0, 1)
    ax_hdr.set_ylim(0, 1)
    ax_hdr.axis("off")
    ax_hdr.add_patch(mpatches.Rectangle((0, 0), 1, 1, facecolor=PALETTE["ink"], edgecolor="none"))
    ax_hdr.add_patch(mpatches.Rectangle((0, 0), 1, 0.06, facecolor=PALETTE["oracle"], edgecolor="none"))
    ax_hdr.text(0.04, 0.62, "THE DEMAND ORACLE  |  Executive Before / After Brief", color="#FFFFFF", fontsize=17.5, fontweight="bold", va="center")
    ax_hdr.text(
        0.04, 0.27,
        f"Probabilistic Hierarchical Retail Demand Forecasting  ·  Horizon h = 28 days  ·  {len(ds.hierarchy.bottom_ids)} SKU×Store series ({len(ds.hierarchy.all_ids)} hierarchy nodes)  ·  ML Backend: {headline['ml_backend']}",
        color="#CBD5E1", fontsize=8.4, va="center",
    )
    ax_hdr.text(
        0.96, 0.62,
        "ONE-PAGE BRIEF", color=PALETTE["oracle_light"], fontsize=8.5, fontweight="bold", ha="right", va="center",
    )

    # Left Card: BEFORE (Legacy baseline)
    ax_left = fig.add_axes([0.04, 0.615, 0.44, 0.24])
    ax_left.set_xlim(0, 1)
    ax_left.set_ylim(0, 1)
    ax_left.axis("off")
    ax_left.add_patch(mpatches.FancyBboxPatch((0.01, 0.02), 0.98, 0.96, boxstyle="round,pad=0.02,rounding_size=0.03", facecolor=PALETTE["bad_bg"], edgecolor=PALETTE["baseline"], linewidth=1.5))
    ax_left.text(0.06, 0.84, "BEFORE · Legacy Heuristic Process", fontsize=11.0, fontweight="bold", color=PALETTE["baseline"])
    ax_left.text(0.06, 0.69, "Measured Benchmarks (Untouched 28-Day Test):", fontsize=8.0, fontweight="bold", color=PALETTE["ink"])
    ax_left.text(0.06, 0.56, f"• Total-Level MAPE (MA-28 proxy):  {headline['test_ma28_total_mape']:.1f}%   |   SNaive: {headline['test_snaive_total_mape']:.1f}%", fontsize=8.2, color=PALETTE["ink"])
    ax_left.text(0.06, 0.44, f"• Hierarchical WRMSSE (SNaive):  {headline['test_snaive_wrmsse']:.3f}   (MA-28: {headline['test_ma28_wrmsse']:.3f})", fontsize=8.2, color=PALETTE["ink"])
    ax_left.text(0.06, 0.32, f"• Test 28d Inventory Cost (q=0.80):  ${headline['test_28d_cost_snaive_usd']:,.0f}  (MA-28: ${headline['test_28d_cost_ma28_usd']:,.0f})", fontsize=8.2, color=PALETTE["ink"])
    ax_left.text(0.06, 0.19, "• Uncertainty & Coherence:  No calibrated intervals; unlinked Excel tabs", fontsize=8.0, color=PALETTE["ink"])
    ax_left.text(0.06, 0.08, "Framing context: illustrative mid-size retailer pitch assumes $2.1M/yr loss (portfolio benchmark).", fontsize=6.6, color=PALETTE["slate"], style="italic")

    # Right Card: AFTER (The Demand Oracle)
    ax_right = fig.add_axes([0.52, 0.615, 0.44, 0.24])
    ax_right.set_xlim(0, 1)
    ax_right.set_ylim(0, 1)
    ax_right.axis("off")
    ax_right.add_patch(mpatches.FancyBboxPatch((0.01, 0.02), 0.98, 0.96, boxstyle="round,pad=0.02,rounding_size=0.03", facecolor=PALETTE["good_bg"], edgecolor=PALETTE["oracle"], linewidth=1.5))
    ax_right.text(0.06, 0.84, "AFTER · The Demand Oracle (MinT + Conformal)", fontsize=11.0, fontweight="bold", color=PALETTE["oracle"])
    ax_right.text(0.06, 0.69, "Measured Outcomes (Untouched 28-Day Test & 4-Fold CV):", fontsize=8.0, fontweight="bold", color=PALETTE["ink"])
    p_cv = headline["cv_dm_oracle_vs_snaive"]["p_model_better"]
    p_str = "< 0.001" if p_cv < 0.001 else f"= {p_cv:.3f}"
    ax_right.text(0.06, 0.56, f"• Total-Level MAPE:  {headline['test_oracle_mint_total_mape']:.1f}%   |   WRMSSE: {headline['test_oracle_mint_wrmsse']:.3f} ({headline['test_wrmsse_reduction_vs_snaive_pct']:+.1f}% vs SNaive)", fontsize=8.2, color=PALETTE["ink"])
    ax_right.text(0.06, 0.44, f"• 4-Fold CV Gain:  {headline['cv_wrmsse_reduction_vs_snaive_pct']:+.1f}% WRMSSE (DM p {p_str}), wins {headline['cv_sku_win_rate_vs_snaive_pct']:.1f}% SKUs", fontsize=8.2, color=PALETTE["ink"])
    ax_right.text(0.06, 0.32, f"• Calibrated Coverage:  80% band = {headline['test_oracle_mint_cov80']*100:.1f}%  |  95% band = {headline['test_oracle_mint_cov95']*100:.1f}%", fontsize=8.2, color=PALETTE["ink"])
    ax_right.text(0.06, 0.19, f"• Annualized Cost Delta (scaled slice):  ${headline['test_annualized_cost_saving_vs_snaive_usd']:+,.0f}/yr vs SNaive", fontsize=8.2, color=PALETTE["ink"])
    ax_right.text(0.06, 0.08, f"Monthly retrain + PSI/KS/MASE drift alerts (live PSI={drift_summary['live_test_monitor']['psi']:.2f}; sim. rot triggers={drift_summary['simulated_silent_rot_stress_test']['retrain_triggered']}).", fontsize=6.6, color=PALETTE["slate"], style="italic")

    # Middle chart: ONE crisp forecast band vs actual over last quarter (91 days)
    ax_mid = fig.add_axes([0.075, 0.255, 0.885, 0.305])
    dates = pd.to_datetime(last_quarter_df.index)
    actual = last_quarter_df["actual"].to_numpy(dtype=float)
    pred = last_quarter_df["oracle_mint"].to_numpy(dtype=float)
    snaive = last_quarter_df["snaive"].to_numpy(dtype=float)
    lo80 = last_quarter_df["lo80"].to_numpy(dtype=float)
    hi80 = last_quarter_df["hi80"].to_numpy(dtype=float)
    lo95 = last_quarter_df["lo95"].to_numpy(dtype=float)
    hi95 = last_quarter_df["hi95"].to_numpy(dtype=float)

    split_idx = int((last_quarter_df["segment"] == "prior_63d_oos").sum())
    split_date = dates[split_idx]

    ax_mid.fill_between(dates, lo95, hi95, color=PALETTE["oracle"], alpha=0.14, label="95% Conformal Band")
    ax_mid.fill_between(dates, lo80, hi80, color=PALETTE["oracle"], alpha=0.28, label="80% Conformal Band")
    ax_mid.plot(dates, actual, color=PALETTE["ink"], lw=1.7, marker="o", ms=2.6, label="Actual Total Daily Units", zorder=5)
    ax_mid.plot(dates, pred, color=PALETTE["oracle"], lw=2.0, label="Oracle-MinT-Conformal Forecast", zorder=4)
    ax_mid.plot(dates, snaive, color=PALETTE["baseline"], lw=1.25, ls="--", alpha=0.85, label="Seasonal Naive Baseline")
    ax_mid.axvline(split_date, color=PALETTE["ink"], ls=":", lw=1.4)
    y_top = max(float(np.max(actual)), float(np.max(snaive)), float(np.max(hi95))) * 1.18
    ax_mid.set_ylim(-25, y_top)
    ax_mid.text(
        split_date - pd.Timedelta(days=1.5), y_top * 0.96, "Prior 63d OOS →",
        ha="right", va="top", fontsize=7.5, color=PALETTE["slate"], fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor=PALETTE["grid"], alpha=0.92),
    )
    ax_mid.text(
        split_date + pd.Timedelta(days=1.5), y_top * 0.96, "← Untouched 28d Final Test",
        ha="left", va="top", fontsize=7.5, color=PALETTE["oracle"], fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor=PALETTE["oracle"], alpha=0.92),
    )
    ax_mid.set_title("Last Quarter Total Daily Demand — Actuals vs Calibrated Probabilistic Forecast Band (All 3 Stores, 36 SKUs)", loc="left", fontsize=10.2, pad=8)
    ax_mid.set_ylabel("Total Units / Day")
    ax_mid.legend(loc="lower left", ncol=5, fontsize=7.4, frameon=True)
    ax_mid.tick_params(axis="x", labelsize=8.0)

    # Bottom candid risk box: "What could go wrong" (wrapped cleanly inside margins)
    ax_bot = fig.add_axes([0.04, 0.042, 0.92, 0.155])
    ax_bot.set_xlim(0, 1)
    ax_bot.set_ylim(0, 1)
    ax_bot.axis("off")
    ax_bot.add_patch(mpatches.FancyBboxPatch((0.0, 0.02), 1.0, 0.95, boxstyle="round,pad=0.015,rounding_size=0.02", facecolor=PALETTE["panel_bg"], edgecolor=PALETTE["slate_light"], linewidth=1.2))
    ax_bot.text(0.02, 0.84, "WHAT COULD GO WRONG  ·  Candid Production Risks & Mitigations", fontsize=9.4, fontweight="bold", color=PALETTE["ink"])
    risks = [
        ("1. Unannounced promos / shocks:", "Conformal coverage assumes exchangeability; unflagged flash sales or competitor stockouts can breach 80% bands. Mitigation: pair PSI/KS drift alerts with planner override flags."),
        (
            "2. Real-world stockout censorship:",
            "Real M5 Walmart sales record 0 during stockouts (censored demand), and promo flags use a 4% price-drop proxy rather than true ad calendars. Mitigation: audit long zero streaks and add ad feeds."
            if not ds.is_synthetic
            else "Evaluates a controlled M5-schema synthetic hierarchy (36 SKUs, 3 stores, 1,096 days). Real SKUs face stockout censorship and cold starts. Mitigation: plug in real Kaggle M5 via config.",
        ),
        ("3. Slice & cost-proxy sensitivity:", "Dollar deltas scale linearly from 28d price proxies (12% hold / 45% stockout) on this 3-store, 36-SKU slice of M5. Mitigation: validate on full SKU gross margins & lead times before scaling."),
    ]
    y_r = 0.67
    for head, desc in risks:
        ax_bot.text(0.022, y_r, head, fontsize=7.5, fontweight="bold", color=PALETTE["baseline"], va="top")
        wrapped = textwrap.fill(desc, width=108)
        ax_bot.text(0.285, y_r, wrapped, fontsize=7.1, color=PALETTE["ink"], va="top", linespacing=1.18)
        y_r -= 0.235 if "\n" in wrapped else 0.185

    ds_label = (
        "Real Walmart M5 (CC BY 4.0 · Zenodo DOI 10.5281/zenodo.12636070 · official eval horizon)"
        if not ds.is_synthetic
        else "synthetic w/ ground truth"
    )
    fig.text(
        0.04, 0.013,
        f"Dataset: {ds.dataset_name} ({ds_label})  ·  Seed = 42  ·  Reproducible via make pipeline  ·  External M5 winner benchmark: ~0.52 WRMSSE.",
        fontsize=6.6, color=PALETTE["slate"], style="italic",
    )
    fig.savefig(save_path, format="pdf")
    plt.close(fig)
    plt.rcParams["text.parse_math"] = True
    return save_path


def make_interactive_dashboard(
    last_quarter_df: pd.DataFrame,
    sku_test_df: pd.DataFrame,
    drift_summary: Dict[str, object],
    headline: Dict[str, object],
    out_path: Path | None = None,
) -> Path:
    """Stage 11: Self-contained interactive Plotly monitoring & forecast-vs-actual HTML dashboard."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    ensure_dirs()
    save_path = out_path or (DASHBOARD_DIR / "monitoring_dashboard.html")
    dates = pd.to_datetime(last_quarter_df.index)
    tl_df = pd.DataFrame(drift_summary["timeline"])

    fig = make_subplots(
        rows=2, cols=2,
        specs=[[{"colspan": 2}, None], [{"type": "xy"}, {"type": "xy"}]],
        subplot_titles=(
            "Total Daily Demand — Forecast vs Actual with Calibrated Conformal Bands (Last Quarter)",
            "Weekly Drift Monitor — Residual PSI",
            "Rolling MASE Ratio & Retrain Trigger",
        ),
        vertical_spacing=0.14,
        horizontal_spacing=0.10,
    )

    # Top span: Interactive forecast vs actual
    fig.add_trace(go.Scatter(x=dates, y=last_quarter_df["hi95"], mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip"), row=1, col=1)
    fig.add_trace(go.Scatter(x=dates, y=last_quarter_df["lo95"], mode="lines", line=dict(width=0), fill="tonexty", fillcolor="rgba(15,118,110,0.14)", name="95% Conformal Band"), row=1, col=1)
    fig.add_trace(go.Scatter(x=dates, y=last_quarter_df["hi80"], mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip"), row=1, col=1)
    fig.add_trace(go.Scatter(x=dates, y=last_quarter_df["lo80"], mode="lines", line=dict(width=0), fill="tonexty", fillcolor="rgba(15,118,110,0.28)", name="80% Conformal Band"), row=1, col=1)
    fig.add_trace(go.Scatter(x=dates, y=last_quarter_df["oracle_mint"], mode="lines", line=dict(color=PALETTE["oracle"], width=2.4), name="Oracle-MinT-Conformal"), row=1, col=1)
    fig.add_trace(go.Scatter(x=dates, y=last_quarter_df["snaive"], mode="lines", line=dict(color=PALETTE["baseline"], width=1.4, dash="dash"), name="Seasonal Naive"), row=1, col=1)
    fig.add_trace(go.Scatter(x=dates, y=last_quarter_df["actual"], mode="lines+markers", marker=dict(size=4.5, color=PALETTE["ink"]), line=dict(color=PALETTE["ink"], width=1.8), name="Actual"), row=1, col=1)

    split_dt = str(dates[int((last_quarter_df["segment"] == "prior_63d_oos").sum())].date())
    fig.add_shape(type="line", x0=split_dt, x1=split_dt, y0=0, y1=1, yref="y domain", line=dict(color=PALETTE["ink"], width=1.4, dash="dot"), row=1, col=1)

    # Bottom left: PSI
    fig.add_trace(go.Scatter(x=tl_df["week"], y=tl_df["psi"], mode="lines+markers", line=dict(color=PALETTE["ink"], width=2), name="Weekly PSI"), row=2, col=1)
    fig.add_hline(y=0.10, line_dash="dash", line_color=PALETTE["amber"], annotation_text="Warn 0.10", row=2, col=1)
    fig.add_hline(y=0.25, line_dash="dash", line_color=PALETTE["baseline"], annotation_text="Alert 0.25", row=2, col=1)

    # Bottom right: Rolling MASE Ratio
    fig.add_trace(go.Scatter(x=tl_df["week"], y=tl_df["mase_ratio"], mode="lines+markers", line=dict(color=PALETTE["oracle"], width=2), name="MASE / Ref"), row=2, col=2)
    trig = tl_df[tl_df["retrain_triggered"]]
    if len(trig) > 0:
        fig.add_trace(go.Scatter(x=trig["week"], y=trig["mase_ratio"], mode="markers", marker=dict(size=12, color="rgba(0,0,0,0)", line=dict(color=PALETTE["baseline"], width=2.5)), name="Retrain Triggered"), row=2, col=2)
    fig.add_hline(y=1.25, line_dash="dash", line_color=PALETTE["baseline"], annotation_text="Trigger 1.25×", row=2, col=2)

    fig.update_layout(
        height=740,
        template="plotly_white",
        paper_bgcolor=PALETTE["bg"],
        plot_bgcolor=PALETTE["bg"],
        title=dict(
            text=(
                f"The Demand Oracle · Live Monitoring Dashboard  |  "
                f"Test WRMSSE: {headline['test_oracle_mint_wrmsse']:.3f} vs SNaive {headline['test_snaive_wrmsse']:.3f} "
                f"({headline['test_wrmsse_reduction_vs_snaive_pct']:+.1f}%)  |  "
                f"80% Cov: {headline['test_oracle_mint_cov80']*100:.1f}%"
            ),
            font=dict(size=15, color=PALETTE["ink"]),
        ),
        legend=dict(orientation="h", yanchor="bottom", y=-0.12, xanchor="center", x=0.5),
    )

    # Build a compact HTML summary wrapper with per-SKU test error table
    sku_agg = (
        sku_test_df.assign(
            abs_err_o=(sku_test_df["actual"] - sku_test_df["oracle_mint"]).abs(),
            abs_err_sn=(sku_test_df["actual"] - sku_test_df["snaive"]).abs(),
            in80=((sku_test_df["actual"] >= sku_test_df["lo80"]) & (sku_test_df["actual"] <= sku_test_df["hi80"])).astype(float),
        )
        .groupby(["series_id", "store", "category", "regime", "cluster"], as_index=False)
        .agg(mae_oracle=("abs_err_o", "mean"), mae_snaive=("abs_err_sn", "mean"), cov_80=("in80", "mean"))
    )
    sku_agg["mae_delta_pct"] = 100.0 * (sku_agg["mae_snaive"] - sku_agg["mae_oracle"]) / sku_agg["mae_snaive"].clip(lower=1e-6)
    sku_agg = sku_agg.sort_values("mae_delta_pct", ascending=False)
    table_html = sku_agg.head(20).to_html(index=False, float_format=lambda v: f"{v:.2f}", classes="tbl")

    plot_html = fig.to_html(full_html=False, include_plotlyjs="cdn")
    full_html = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>The Demand Oracle — Monitoring Dashboard</title>
  <style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; background: {PALETTE['bg']}; color: {PALETTE['ink']}; margin: 0; padding: 24px 36px; }}
    .kpis {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; margin-bottom: 18px; }}
    .card {{ background: #fff; border: 1px solid {PALETTE['grid']}; border-top: 3px solid {PALETTE['oracle']}; border-radius: 8px; padding: 12px 16px; }}
    .card.alert {{ border-top-color: {PALETTE['baseline']}; }}
    .klabel {{ font-size: 12px; color: {PALETTE['slate']}; text-transform: uppercase; letter-spacing: 0.04em; }}
    .kval {{ font-size: 24px; font-weight: 700; margin-top: 4px; }}
    .tbl {{ width: 100%; border-collapse: collapse; background: #fff; font-size: 12.5px; margin-top: 12px; }}
    .tbl th, .tbl td {{ border-bottom: 1px solid {PALETTE['grid']}; padding: 7px 10px; text-align: left; }}
    .tbl th {{ background: {PALETTE['panel_bg']}; }}
    .note {{ font-size: 12px; color: {PALETTE['slate']}; margin-top: 14px; }}
  </style>
</head>
<body>
  <div class="kpis">
    <div class="card"><div class="klabel">Test WRMSSE (MinT)</div><div class="kval">{headline['test_oracle_mint_wrmsse']:.3f}</div><div class="note">{headline['test_wrmsse_reduction_vs_snaive_pct']:+.1f}% vs SNaive ({headline['test_snaive_wrmsse']:.3f})</div></div>
    <div class="card"><div class="klabel">4-Fold CV SKU Win Rate</div><div class="kval">{headline['cv_sku_win_rate_vs_snaive_pct']:.1f}%</div><div class="note">BH-FDR q&lt;0.05: {headline['cv_sku_sig_fdr05_pct']:.1f}% of SKUs</div></div>
    <div class="card"><div class="klabel">80% Conformal Coverage</div><div class="kval">{headline['test_oracle_mint_cov80']*100:.1f}%</div><div class="note">95% Band: {headline['test_oracle_mint_cov95']*100:.1f}%</div></div>
    <div class="card {'alert' if drift_summary['live_test_monitor']['retrain_triggered'] else ''}"><div class="klabel">Live Drift Status</div><div class="kval">{'RETRAIN' if drift_summary['live_test_monitor']['retrain_triggered'] else 'HEALTHY'}</div><div class="note">PSI={drift_summary['live_test_monitor']['psi']:.3f} · Sim. Rot PSI={drift_summary['simulated_silent_rot_stress_test']['psi']:.2f}</div></div>
  </div>
  {plot_html}
  <h3>Top 20 SKU×Store Test Performance (Oracle-MinT-Conformal vs Seasonal Naive)</h3>
  {table_html}
  <p class="note">Note: Charts require CDN access to Plotly.js; static PNG versions are saved in <code>reports/figures/</code>. Live values generated directly from the reproducible pipeline run.</p>
</body>
</html>
"""
    save_path.write_text(full_html, encoding="utf-8")
    return save_path
