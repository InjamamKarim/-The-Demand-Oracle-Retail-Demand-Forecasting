"""Stage 3: 4-panel EDA figure (STL, ACF/PACF grid, calendar heatmap, zero-inflation & ADI-CV^2)."""

from __future__ import annotations

from pathlib import Path

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.seasonal import STL

from src.audit import syntetos_boylan_stats
from src.config import FIGURES_DIR, PALETTE, ensure_dirs, set_plot_style
from src.data import DemandDataset


def make_eda_figure(ds: DemandDataset, out_path: Path | None = None) -> Path:
    """Create a publication-grade 4-panel EDA overview figure."""
    ensure_dirs()
    set_plot_style()
    save_path = out_path or (FIGURES_DIR / "stage3_eda_4panel.png")

    # Interpolate solely for visual STL display (model preprocessing strictly fits on train only)
    total_s = ds.all_sales["TOTAL"].interpolate(method="time").bfill().ffill()
    # Focus STL on last 18 months for crisp visual legibility of weekly + holiday rhythm
    total_recent = total_s.iloc[-540:]
    stl_res = STL(total_recent, period=7, robust=True).fit()

    fig = plt.figure(figsize=(15.5, 10.5))
    fig.suptitle("Stage 3 · Exploratory Data Analysis — Retail Demand Structure (4-Panel Summary)", y=0.985)
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.34, wspace=0.25, left=0.06, right=0.97, top=0.91, bottom=0.07)

    # Panel A: STL decomposition stacked sub-axes
    gs_stl = gridspec.GridSpecFromSubplotSpec(4, 1, subplot_spec=gs[0, 0], hspace=0.18)
    stl_items = [
        ("Observed", total_recent.values, PALETTE["ink"]),
        ("Trend", stl_res.trend.values, PALETTE["oracle"]),
        ("Seasonal (s=7)", stl_res.seasonal.values, PALETTE["indigo"]),
        ("Residual", stl_res.resid.values, PALETTE["baseline"]),
    ]
    for i, (label, vals, color) in enumerate(stl_items):
        ax = fig.add_subplot(gs_stl[i, 0])
        ax.plot(total_recent.index, vals, color=color, linewidth=0.95 if i != 1 else 1.6)
        ax.set_ylabel(label, fontsize=7.8, color=color, fontweight="bold")
        ax.tick_params(axis="y", labelsize=7.0)
        if i == 0:
            ax.set_title("A. Robust STL Decomposition — Total Daily Units (period = 7, last 540 days)", loc="left", fontsize=10.5)
        if i < 3:
            ax.set_xticklabels([])
        else:
            ax.tick_params(axis="x", labelsize=7.8)

    # Panel B: ACF / PACF grid (Smooth vs Seasonal vs Intermittent)
    gs_acf = gridspec.GridSpecFromSubplotSpec(3, 2, subplot_spec=gs[0, 1], hspace=0.48, wspace=0.25)
    reps = [
        ("Smooth", ds.meta[ds.meta["regime"] == "smooth"].index[0], PALETTE["oracle"]),
        ("Promo Spiky", ds.meta[ds.meta["regime"] == "promo_spiky"].index[0], PALETTE["amber"]),
        ("Intermittent", ds.meta[ds.meta["regime"] == "intermittent"].index[0], PALETTE["baseline"]),
    ]
    for r, (label, sid, col) in enumerate(reps):
        y_rep = ds.bottom_sales[sid].interpolate(method="time").bfill().ffill().to_numpy()
        ax_a = fig.add_subplot(gs_acf[r, 0])
        ax_p = fig.add_subplot(gs_acf[r, 1])
        plot_acf(y_rep, lags=28, ax=ax_a, color=col, vlines_kwargs={"color": col, "linewidth": 1.0}, title="", zero=False)
        plot_pacf(y_rep, lags=28, ax=ax_p, color=col, vlines_kwargs={"color": col, "linewidth": 1.0}, title="", zero=False, method="ywm")
        ax_a.set_ylim(-0.35, 1.0)
        ax_p.set_ylim(-0.35, 1.0)
        ax_a.set_ylabel(label, fontsize=8.0, fontweight="bold", color=col)
        ax_a.tick_params(labelsize=7.0)
        ax_p.tick_params(labelsize=7.0)
        if r == 0:
            ax_a.set_title("B. ACF (lags 1–28)", loc="left", fontsize=9.8, fontweight="bold")
            ax_p.set_title("PACF (lags 1–28)", loc="left", fontsize=9.8, fontweight="bold")
        if r == 2:
            ax_a.set_xlabel("Lag (days)", fontsize=8.0)
            ax_p.set_xlabel("Lag (days)", fontsize=8.0)

    # Panel C: Calendar Heatmap (Day of Week x Month mean total daily sales)
    ax_cal = fig.add_subplot(gs[1, 0])
    cal_df = pd.DataFrame({
        "sales": total_s,
        "dow": ds.calendar["dow"],
        "month": ds.calendar["month"],
        "is_closed": ds.calendar["is_closed"],
    })
    cal_open = cal_df[cal_df["is_closed"] == 0]
    pivot = cal_open.pivot_table(index="dow", columns="month", values="sales", aggfunc="mean")
    im = ax_cal.imshow(pivot.values, aspect="auto", cmap="YlGnBu", interpolation="nearest")
    ax_cal.set_yticks(range(7))
    ax_cal.set_yticklabels(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
    ax_cal.set_xticks(range(12))
    ax_cal.set_xticklabels(["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])
    ax_cal.grid(False)
    for ri in range(pivot.shape[0]):
        for ci in range(pivot.shape[1]):
            val = pivot.values[ri, ci]
            txt_col = "white" if val > np.nanpercentile(pivot.values, 68) else PALETTE["ink"]
            ax_cal.text(ci, ri, f"{val:.0f}", ha="center", va="center", fontsize=6.6, color=txt_col)
    cbar = fig.colorbar(im, ax=ax_cal, fraction=0.04, pad=0.02)
    cbar.set_label("Mean Total Units / Day", fontsize=8.0)
    ax_cal.set_title("C. Calendar Heatmap — Mean Open-Day Total Sales (DOW × Month)", loc="left", fontsize=10.5)

    # Panel D: Zero-inflation histogram + Syntetos-Boylan ADI–CV^2 inset
    gs_zero = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[1, 1], wspace=0.30, width_ratios=[1.05, 1.0])
    ax_h = fig.add_subplot(gs_zero[0, 0])
    is_closed = ds.calendar["is_closed"].to_numpy() == 1
    zero_rates = []
    adis, cv2s, regimes = [], [], []
    for sid in ds.hierarchy.bottom_ids:
        y = ds.bottom_sales[sid].to_numpy(dtype=float)
        yo = y[(~is_closed) & (~np.isnan(y))]
        zero_rates.append(float(np.mean(yo == 0)) * 100.0)
        adi, cv2, _ = syntetos_boylan_stats(yo)
        adis.append(adi)
        cv2s.append(cv2)
        regimes.append(ds.meta.loc[sid, "regime"])

    ax_h.hist(zero_rates, bins=14, color=PALETTE["oracle"], alpha=0.82, edgecolor="white", linewidth=0.9)
    ax_h.axvline(40.0, color=PALETTE["baseline"], linestyle="--", linewidth=1.3, label="Intermittent cut (40%)")
    ax_h.set_xlabel("Open-day zero sales (%)")
    ax_h.set_ylabel("Number of SKU × Store series")
    ax_h.set_title("D. Zero-Inflation Distribution", loc="left", fontsize=10.0)
    ax_h.legend(loc="upper right", fontsize=7.6)

    ax_sb = fig.add_subplot(gs_zero[0, 1])
    reg_colors = {
        "smooth": PALETTE["oracle"],
        "seasonal": PALETTE["indigo"],
        "promo_spiky": PALETTE["amber"],
        "intermittent": PALETTE["baseline"],
    }
    for reg, col in reg_colors.items():
        mask = [r == reg for r in regimes]
        ax_sb.scatter(
            [a for a, m in zip(adis, mask) if m],
            [c for c, m in zip(cv2s, mask) if m],
            color=col, s=55, alpha=0.88, edgecolor="white", linewidth=0.7, label=reg.replace("_", " ").title()
        )
    ax_sb.axvline(1.32, color=PALETTE["slate"], linestyle="--", linewidth=1.0)
    ax_sb.axhline(0.49, color=PALETTE["slate"], linestyle="--", linewidth=1.0)
    ax_sb.set_ylim(0.0, 0.60)
    ax_sb.text(1.42, 0.03, "Intermittent\n(Croston/SBA)", fontsize=6.7, color=PALETTE["slate"])
    ax_sb.text(0.92, 0.52, "Erratic (CV²≥0.49)", fontsize=6.4, color=PALETTE["slate"])
    ax_sb.set_xscale("log")
    max_adi = max(max(adis), 2.5)
    ticks = [t for t in [1.0, 1.32, 2.0, 3.0, 5.0, 10.0] if t <= max_adi * 1.15]
    ax_sb.set_xticks(ticks)
    ax_sb.set_xticklabels([f"{t:g}" for t in ticks])
    ax_sb.minorticks_off()
    ax_sb.set_xlabel("ADI (avg days between demand)")
    ax_sb.set_ylabel("CV² (nonzero size variance)")
    ax_sb.set_title("Syntetos–Boylan Demand Map", loc="left", fontsize=10.0)
    ax_sb.legend(loc="upper right", fontsize=7.0)

    fig.text(
        0.06, 0.015,
        f"Source: {ds.dataset_name} ({len(ds.hierarchy.bottom_ids)} SKU×Store series, {len(ds.dates)} days: "
        f"{ds.dates.min().date()} to {ds.dates.max().date()}). Christmas closures excluded from open-day stats.",
        fontsize=8.0, color=PALETTE["slate"], style="italic"
    )
    fig.savefig(save_path, dpi=180)
    plt.close(fig)
    return save_path
