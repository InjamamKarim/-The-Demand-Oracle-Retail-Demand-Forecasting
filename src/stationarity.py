"""Stage 5: Joint ADF + KPSS stationarity testing and Hyndman-Khandakar-style AICc auto-ARIMA selection."""

from __future__ import annotations

import warnings
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import adfuller, kpss

from src.config import TABLES_DIR, ensure_dirs
from src.data import DemandDataset
from src.preprocess import TrainOnlyPreprocessor


def joint_adf_kpss(y: np.ndarray, alpha: float = 0.05) -> Dict[str, object]:
    """Run ADF (H0: unit root) and KPSS (H0: stationary) jointly and classify outcome."""
    y = np.asarray(y, dtype=float)
    y = y[np.isfinite(y)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        adf_stat, adf_p, adf_lags, *_ = adfuller(y, autolag="AIC")
        kpss_stat, kpss_p, kpss_lags, _ = kpss(y, regression="c", nlags="auto")

    adf_reject = adf_p < alpha      # rejects unit root -> suggests stationary
    kpss_reject = kpss_p < alpha    # rejects stationarity -> suggests non-stationary

    if adf_reject and not kpss_reject:
        verdict = "Stationary"
    elif not adf_reject and kpss_reject:
        verdict = "Non-stationary (unit root)"
    elif adf_reject and kpss_reject:
        verdict = "Trend/structural-break stationary (difference or detrend)"
    else:
        verdict = "Inconclusive (low power)"

    return {
        "adf_stat": round(float(adf_stat), 3),
        "adf_p": round(float(adf_p), 4),
        "adf_lags": int(adf_lags),
        "kpss_stat": round(float(kpss_stat), 3),
        "kpss_p": round(float(kpss_p), 4),
        "kpss_lags": int(kpss_lags),
        "verdict": verdict,
    }


def _select_d_hk(y: np.ndarray, max_d: int = 2) -> int:
    """KPSS-based differencing order selection matching Hyndman-Khandakar spirit."""
    cur = np.asarray(y, dtype=float)
    for d in range(max_d):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            _, p_val, _, _ = kpss(cur, regression="c", nlags="auto")
        if p_val >= 0.05:
            return d
        cur = np.diff(cur)
    return max_d


def auto_arima_aicc(
    y: np.ndarray,
    exog: np.ndarray | None = None,
    d: int | None = None,
    max_p: int = 3,
    max_q: int = 3,
    candidates: List[Tuple[int, int]] | None = None,
) -> Tuple[Tuple[int, int, int], float, object]:
    """Hyndman-Khandakar-inspired AICc order selection for ARIMA(p, d, q) using MLE."""
    y = np.asarray(y, dtype=float)
    if d is None:
        d = min(_select_d_hk(y, max_d=1), 1)  # daily retail sales rarely need d>1

    if candidates is None:
        candidates = [(p, q) for p in range(max_p + 1) for q in range(max_q + 1) if p + q <= 4]

    best_aicc = float("inf")
    best_order = (1, d, 1)
    best_res = None
    n = len(y) - d

    for p, q in candidates:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                mod = SARIMAX(
                    y,
                    exog=exog,
                    order=(p, d, q),
                    trend="c" if d == 0 else "n",
                    enforce_stationarity=True,
                    enforce_invertibility=True,
                )
                res = mod.fit(disp=False, maxiter=60)
            k = len(res.params)
            if n - k - 1 <= 0:
                continue
            aicc = float(res.aic + (2.0 * k * (k + 1.0)) / (n - k - 1.0))
            if np.isfinite(aicc) and aicc < best_aicc:
                best_aicc = aicc
                best_order = (p, d, q)
                best_res = res
        except Exception:
            continue

    if best_res is None:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            mod = SARIMAX(y, exog=exog, order=(0, 1, 1), enforce_stationarity=False, enforce_invertibility=False)
            best_res = mod.fit(disp=False, maxiter=50)
        best_order = (0, 1, 1)
        best_aicc = float(best_res.aic)
    return best_order, best_aicc, best_res


def run_stationarity_study(ds: DemandDataset, train_end_idx: int, save: bool = True) -> pd.DataFrame:
    """Run joint ADF+KPSS (levels + first diff) and auto-ARIMA order selection per regime representative."""
    prep = TrainOnlyPreprocessor(fourier_order=3)
    train_imp, train_log = prep.fit_transform_bottom(
        ds.bottom_sales, ds.prices, ds.promos, ds.calendar, train_end_idx=train_end_idx
    )

    rows = []
    # Run on ALL 36 series for stationarity stats; run auto-ARIMA on 2 reps per regime (8 series) for speed
    selected_reps = set()
    for reg in sorted(ds.meta["regime"].unique()):
        sids = ds.meta[ds.meta["regime"] == reg].index.tolist()[:2]
        selected_reps.update(sids)

    for sid in ds.hierarchy.bottom_ids:
        y_lvl = train_log[sid].to_numpy(dtype=float)
        res_lvl = joint_adf_kpss(y_lvl)
        res_diff = joint_adf_kpss(np.diff(y_lvl))

        hk_order = ""
        hk_aicc = np.nan
        if sid in selected_reps:
            order, aicc, _ = auto_arima_aicc(y_lvl, d=None, max_p=3, max_q=3)
            hk_order = str(order)
            hk_aicc = round(aicc, 2)

        rows.append({
            "series_id": sid,
            "true_regime": ds.meta.loc[sid, "regime"],
            "inferred_cluster": prep.clusters_[sid],
            "level_adf_stat": res_lvl["adf_stat"],
            "level_adf_p": res_lvl["adf_p"],
            "level_kpss_stat": res_lvl["kpss_stat"],
            "level_kpss_p": res_lvl["kpss_p"],
            "level_verdict": res_lvl["verdict"],
            "diff1_adf_p": res_diff["adf_p"],
            "diff1_kpss_p": res_diff["kpss_p"],
            "diff1_verdict": res_diff["verdict"],
            "hk_auto_arima_order": hk_order,
            "hk_aicc": hk_aicc,
        })

    df = pd.DataFrame(rows).set_index("series_id")
    if save:
        ensure_dirs()
        df.to_csv(TABLES_DIR / "stationarity_and_autoarima.csv")
    return df
