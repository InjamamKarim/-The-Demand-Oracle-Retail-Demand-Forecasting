"""Generate the Stage 7 Jupyter notebook: Estimation, MLE, Kalman Filter, HAC AR, and Purged ML."""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf


def build_notebook() -> Path:
    nb = nbf.v4.new_notebook()
    nb.metadata = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.10"},
    }

    cells = [
        nbf.v4.new_markdown_cell(
            """# Stage 7 · Estimation & Theory Verification Notebook

**Project:** The Demand Oracle — Probabilistic Hierarchical Retail Demand Forecasting  
This notebook walks through how each parameter family is estimated **strictly inside the training split**, highlighting the senior theoretical nuances behind the code:

1. **MLE for ARIMA / SARIMA** (`statsmodels.SARIMAX` with `log1p` variance stabilization + annual Fourier regressors).
2. **Kalman Filter / Smoother for State Space UCM** (`UnobservedComponents`: local linear trend + stochastic weekly seasonal + missing POS outage imputation).
3. **ETS(A,N,N) ≡ ARIMA(0,1,1) ≡ Local Level State Space** numerical equivalence check.
4. **Regularized AR(p) lags vs Naive OLS:** Hurwicz small-sample downward bias and **Newey–West HAC** vs naive OLS standard errors.
5. **Global ML Challenger (`LightGBM` / `HistGBM`):** Direct horizon-conditioned panel features with explicit **target purging** (`target_date < train_end_date`).
6. **Residual Diagnostics:** Ljung–Box, ARCH-LM, CUSUM stability, and the **MA-7 of residuals** white-noise check.
"""
        ),
        nbf.v4.new_code_cell(
            """import sys, os, json, warnings
from pathlib import Path
warnings.filterwarnings("ignore")

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.config import load_config, set_plot_style, PALETTE
from src.data import load_dataset
from src.preprocess import TrainOnlyPreprocessor, evaluate_kalman_imputation_accuracy
from src.stationarity import joint_adf_kpss, auto_arima_aicc
from src.stats_tests import ar_ols_vs_hac, hurwicz_bias_simulation
from src.theory_proofs import prove_ets_arima_statespace_equivalence
from src.models.classical import fit_predict_sarima, fit_predict_ucm, fit_predict_ar_ridge
from src.models.ml_challenger import _build_panel_features, ml_backend_name
from src.diagnostics import diagnose_residuals

set_plot_style()
cfg = load_config()
ds = load_dataset(cfg)
train_end = cfg["validation"]["val_starts"][0]
print(f"Loaded {ds.dataset_name}: {ds.bottom_sales.shape[0]} days x {ds.bottom_sales.shape[1]} bottom series")
print(f"Training slice for estimation walkthrough: [0 : {train_end}) ({ds.dates[0].date()} .. {ds.dates[train_end-1].date()})")
print(f"Active ML backend: {ml_backend_name()}")
"""
        ),
        nbf.v4.new_markdown_cell("## 1. Kalman Smoothing for Missing POS Outages (vs Linear Interpolation)"),
        nbf.v4.new_code_cell(
            """kf_eval = evaluate_kalman_imputation_accuracy(ds, train_end_idx=train_end)
if len(kf_eval) > 0:
    print(f"Evaluated on {int(kf_eval['n_outage_days'].sum())} masked POS outage cells across {len(kf_eval)} SKU×Store series.")
    print(f"Mean Imputation MAE — Kalman Smoother: {kf_eval['kalman_mae'].mean():.2f}  |  Linear Interp: {kf_eval['linear_mae'].mean():.2f}")
    display(kf_eval.groupby("regime")[["kalman_mae", "linear_mae"]].mean().round(2))
else:
    print(f"Real M5 dataset ({ds.dataset_name}) contains 0 NaN cells (closures/stockouts are coded as 0).")
    print("Kalman smoothing imputation is validated on controlled synthetic POS outages in tests/test_pipeline.py.")
    # Demonstrate Kalman smoother masking 3 days inside train on first smooth series
    sid_demo = ds.meta[ds.meta["regime"] == "smooth"].index[0]
    y_demo = ds.bottom_sales[sid_demo].iloc[:train_end].copy()
    true_vals = y_demo.iloc[300:303].to_numpy()
    y_masked = y_demo.copy(); y_masked.iloc[300:303] = np.nan
    from src.preprocess import kalman_impute_series
    y_kf, n_imp = kalman_impute_series(y_masked, ds.calendar["is_closed"].iloc[:train_end].to_numpy())
    print(f"Demo mask ({sid_demo}, 3 days): true={true_vals.tolist()}, Kalman={y_kf.iloc[300:303].round(1).tolist()}")
"""
        ),
        nbf.v4.new_markdown_cell("## 2. Joint ADF + KPSS Stationarity & Hyndman–Khandakar Auto-ARIMA Order Selection"),
        nbf.v4.new_code_cell(
            """prep = TrainOnlyPreprocessor(fourier_order=3)
train_imp, train_log = prep.fit_transform_bottom(ds.bottom_sales, ds.prices, ds.promos, ds.calendar, train_end_idx=train_end)

smooth_sid = ds.meta[ds.meta["regime"] == "smooth"].index[0]
seasonal_sid = ds.meta[ds.meta["regime"] == "seasonal"].index[0]
inter_sid = ds.meta[ds.meta["regime"] == "intermittent"].index[0]

rows = []
for sid in [smooth_sid, seasonal_sid, inter_sid]:
    y_l = train_log[sid].to_numpy()
    lvl = joint_adf_kpss(y_l)
    d1 = joint_adf_kpss(np.diff(y_l))
    order, aicc, _ = auto_arima_aicc(y_l, d=None, candidates=[(1,0),(2,0),(1,1),(2,1),(0,1),(1,2)])
    rows.append({"series": sid, "regime": ds.meta.loc[sid,"regime"], "lvl_verdict": lvl["verdict"],
                 "lvl_adf_p": lvl["adf_p"], "lvl_kpss_p": lvl["kpss_p"], "d1_verdict": d1["verdict"],
                 "hk_order": str(order), "aicc": round(aicc, 1)})
pd.DataFrame(rows)
"""
        ),
        nbf.v4.new_markdown_cell("## 3. Unifying Theory Proof: ETS(A,N,N) ≡ ARIMA(0,1,1) ≡ Local Level State Space"),
        nbf.v4.new_code_cell(
            """eq = prove_ets_arima_statespace_equivalence(train_imp[smooth_sid].to_numpy(), h=28)
{k: v for k, v in eq.items() if k != "forecast_paths"}
"""
        ),
        nbf.v4.new_markdown_cell("## 4. Why Naive OLS on Lags Is Wrong: Newey–West HAC vs OLS SEs & Hurwicz Bias"),
        nbf.v4.new_code_cell(
            """hac_tbl = ar_ols_vs_hac(train_log[smooth_sid].to_numpy(), p=7)
print("AR(7) OLS vs Newey-West HAC standard errors on", smooth_sid)
display(hac_tbl)

hurwicz_df = hurwicz_bias_simulation(phi_true=0.85, sample_sizes=(25, 50, 100, 250), n_reps=250, seed=42)
print("\\nHurwicz small-sample downward bias Monte Carlo (true phi = 0.85):")
hurwicz_df
"""
        ),
        nbf.v4.new_markdown_cell("## 5. Two-Stage Ridge + MLE Estimation: SARIMA(1,0,1)(1,1,1)₇ + Fourier vs State Space UCM"),
        nbf.v4.new_code_cell(
            """train_dates = ds.dates[:train_end]
fut_dates = ds.dates[train_end : train_end + 28]
ex_tr = prep.get_exog(seasonal_sid, train_dates, ds.calendar, ds.promos, ds.prices, include_fourier=True)
ex_fut = prep.get_exog(seasonal_sid, fut_dates, ds.calendar, ds.promos, ds.prices, include_fourier=True)
cols = [c for c in ex_tr.columns if c != "is_closed"]

y_tr = train_imp[seasonal_sid].to_numpy()
y_va = ds.bottom_sales.loc[fut_dates, seasonal_sid].to_numpy()
is_cl = ds.calendar.loc[fut_dates, "is_closed"].to_numpy()

res_sarima = fit_predict_sarima(y_tr, ex_tr[cols].to_numpy(), ex_fut[cols].to_numpy(), h=28, is_closed_future=is_cl)
res_ucm = fit_predict_ucm(y_tr, ex_tr[cols].to_numpy(), ex_fut[cols].to_numpy(), h=28, is_closed_future=is_cl)
res_ar = fit_predict_ar_ridge(y_tr, ex_tr[cols].to_numpy(), ex_fut[cols].to_numpy(), h=28, is_closed_future=is_cl)

diag_df = pd.DataFrame([
    diagnose_residuals("SARIMA", seasonal_sid, res_sarima.residuals),
    diagnose_residuals("StateSpace-UCM", seasonal_sid, res_ucm.residuals),
    diagnose_residuals("AR-Ridge", seasonal_sid, res_ar.residuals),
])
display(diag_df[["model", "resid_mean", "resid_std", "lb_p_lag7", "lb_p_lag28", "arch_lm_p", "cusum_max_abs", "ma7_white_noise_ratio"]])

fig, ax = plt.subplots(figsize=(11, 3.8))
ax.plot(fut_dates, y_va, "o-", color=PALETTE["ink"], lw=1.6, ms=4, label="Actual (Fold 1 Val)")
ax.plot(fut_dates, res_sarima.mean, "-", color=PALETTE["indigo"], lw=1.9, label="SARIMA + Fourier")
ax.plot(fut_dates, res_ucm.mean, "--", color=PALETTE["oracle"], lw=1.9, label="StateSpace-UCM (Kalman)")
ax.fill_between(fut_dates, res_ucm.quantiles[0.10], res_ucm.quantiles[0.90], color=PALETTE["oracle"], alpha=0.18, label="UCM 80% PI")
ax.set_title(f"28-Day Out-of-Sample Fit — {seasonal_sid} (Fold 1)")
ax.set_ylabel("Units / day")
ax.legend(ncol=4, fontsize=8.0)
plt.tight_layout()
plt.show()
"""
        ),
        nbf.v4.new_markdown_cell("## 6. Direct Multi-Horizon Purged Feature Audit (ML Challenger)"),
        nbf.v4.new_code_cell(
            """sales_mat = train_imp.to_numpy(dtype=float)
pad = np.zeros((len(ds.dates) - train_end, sales_mat.shape[1]))
sales_full_safe = np.vstack([sales_mat, pad])
prices_mat = ds.prices[ds.hierarchy.bottom_ids].to_numpy(dtype=float)
promos_mat = ds.promos[ds.hierarchy.bottom_ids].to_numpy(dtype=float)

X_tr, y_tr_ml, _, taus = _build_panel_features(
    sales_full_safe, prices_mat, promos_mat, ds.calendar, ds.meta.loc[ds.hierarchy.bottom_ids],
    origin_date=ds.dates[0], price_means=np.nanmean(prices_mat[:train_end], axis=0),
    horizon_max=28, train_end_idx=train_end, is_inference=False,
)
print(f"Purged training matrix shape: {X_tr.shape}")
print(f"Max target index in training rows: {int(taus.max())}  (strictly < cutoff {train_end} -> ZERO target leakage!)")
assert int(taus.max()) < train_end
"""
        ),
        nbf.v4.new_markdown_cell("## 7. Saved Pipeline Scorecard Snapshot"),
        nbf.v4.new_code_cell(
            """tbl_path = ROOT / "artifacts" / "tables" / "stage10_final_test_scorecard.csv"
if tbl_path.exists():
    sc = pd.read_csv(tbl_path)
    display(sc[["model", "wrmsse", "mase", "smape", "total_mape", "crps", "cov_80", "cov_95", "sku_win_rate_vs_snaive"]].round(4))
else:
    print("Run `python -m src.run_pipeline` first to populate Stage 10 scorecard.")
"""
        ),
    ]

    nb.cells = cells
    out_path = Path(__file__).resolve().parent.parent / "notebooks" / "estimation_and_diagnostics.ipynb"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        nbf.write(nb, f)
    print(f"Wrote notebook: {out_path}")
    return out_path


if __name__ == "__main__":
    build_notebook()
