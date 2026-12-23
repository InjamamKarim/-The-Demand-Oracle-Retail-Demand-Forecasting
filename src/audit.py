"""Stage 2: Data quality audit — timestamp regularity, missing days, zero-inflation, Syntetos-Boylan demand typing, and outliers."""

from __future__ import annotations

import json
from typing import Dict, Tuple

import numpy as np
import pandas as pd

from src.config import TABLES_DIR, ensure_dirs
from src.data import DemandDataset


def syntetos_boylan_stats(y: np.ndarray) -> Tuple[float, float, str]:
    """Compute ADI (Average Demand Interval) and CV^2 of nonzero demand sizes.

    Thresholds follow Syntetos & Boylan (2005): ADI=1.32, CV^2=0.49.
    """
    y_clean = y[~np.isnan(y)]
    nz_idx = np.where(y_clean > 0)[0]
    if len(nz_idx) < 2:
        return float("inf"), float("inf"), "lumpy"
    intervals = np.diff(nz_idx)
    adi = float(np.mean(intervals))
    nz_vals = y_clean[nz_idx]
    mean_nz = float(np.mean(nz_vals))
    cv2 = float((np.std(nz_vals, ddof=1) / mean_nz) ** 2) if mean_nz > 0 else 0.0

    if adi < 1.32 and cv2 < 0.49:
        sbc = "smooth"
    elif adi >= 1.32 and cv2 < 0.49:
        sbc = "intermittent"
    elif adi < 1.32 and cv2 >= 0.49:
        sbc = "erratic"
    else:
        sbc = "lumpy"
    return adi, cv2, sbc


def run_data_audit(ds: DemandDataset, save: bool = True) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """Produce per-SKU data-quality audit table and dataset-level summary dictionary."""
    dates = ds.dates
    diffs = np.diff(dates.view("int64")) // (86400 * 10**9)
    expected_regular = bool(np.all(diffs == 1))
    n_gaps = int(np.sum(diffs != 1))

    is_closed = ds.calendar["is_closed"].to_numpy() == 1
    n_closed_days = int(is_closed.sum())

    rows = []
    for sid in ds.hierarchy.bottom_ids:
        y = ds.bottom_sales[sid].to_numpy(dtype=float)
        promo = ds.promos[sid].to_numpy(dtype=float)
        n_missing = int(np.isnan(y).sum())
        n_neg = int(np.sum(y[~np.isnan(y)] < 0))
        open_mask = (~is_closed) & (~np.isnan(y))
        y_open = y[open_mask]
        zero_rate = float(np.mean(y_open == 0)) if len(y_open) else 0.0

        adi, cv2, sbc_class = syntetos_boylan_stats(y_open)

        # Robust outlier check using modified Z-score (MAD) on positive open days
        pos = y_open[y_open > 0]
        if len(pos) >= 10:
            med = float(np.median(pos))
            mad = float(np.median(np.abs(pos - med)))
            if mad > 0:
                mod_z = 0.6745 * np.abs(y_open - med) / mad
                outlier_mask = mod_z > 4.5
            else:
                q75, q25 = np.percentile(pos, [75, 25])
                iqr = max(q75 - q25, 1.0)
                outlier_mask = y_open > (q75 + 3.0 * iqr)
            n_outliers = int(outlier_mask.sum())
            promo_open = promo[open_mask]
            n_promo_outliers = int(np.sum(outlier_mask & (promo_open == 1)))
        else:
            n_outliers = 0
            n_promo_outliers = 0

        rows.append({
            "series_id": sid,
            "store": ds.meta.loc[sid, "store"],
            "category": ds.meta.loc[sid, "category"],
            "true_regime": ds.meta.loc[sid, "regime"],
            "sbc_class": sbc_class,
            "n_days": len(y),
            "missing_pos_days": n_missing,
            "closed_days": n_closed_days,
            "negative_sales": n_neg,
            "zero_rate_open": round(zero_rate, 4),
            "adi": round(adi, 3),
            "cv2": round(cv2, 3),
            "mean_open": round(float(np.mean(y_open)), 2),
            "std_open": round(float(np.std(y_open, ddof=1)), 2),
            "max_sale": int(np.max(y_open)),
            "mad_outliers": n_outliers,
            "promo_explained_outliers": n_promo_outliers,
            "promo_rate": round(float(np.mean(promo[~is_closed])), 4),
        })

    audit_df = pd.DataFrame(rows).set_index("series_id")
    summary: Dict[str, object] = {
        "dataset_name": ds.dataset_name,
        "is_synthetic": ds.is_synthetic,
        "date_start": str(dates.min().date()),
        "date_end": str(dates.max().date()),
        "n_days": int(len(dates)),
        "timestamp_regular_daily": expected_regular,
        "timestamp_gaps": n_gaps,
        "n_bottom_series": int(len(ds.hierarchy.bottom_ids)),
        "n_total_hierarchy_nodes": int(len(ds.hierarchy.all_ids)),
        "total_missing_pos_cells": int(audit_df["missing_pos_days"].sum()),
        "scheduled_closed_days_per_store": n_closed_days,
        "negative_sales_cells": int(audit_df["negative_sales"].sum()),
        "total_mad_outliers": int(audit_df["mad_outliers"].sum()),
        "promo_explained_outliers": int(audit_df["promo_explained_outliers"].sum()),
        "mean_zero_rate_intermittent": round(
            float(audit_df.loc[audit_df["true_regime"] == "intermittent", "zero_rate_open"].mean()), 4
        ) if (audit_df["true_regime"] == "intermittent").any() else 0.0,
        "sbc_counts": audit_df["sbc_class"].value_counts().to_dict(),
    }

    if save:
        ensure_dirs()
        audit_df.to_csv(TABLES_DIR / "data_quality_audit.csv")
        with (TABLES_DIR / "data_quality_summary.json").open("w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
    return audit_df, summary
