# Model Card — The Demand Oracle (v1.0)

## 1. Model Details
- **System:** `Oracle-MinT-Conformal` — cluster-routed probabilistic forecasting ensemble with **MinT-shrink** hierarchical reconciliation (Schäfer–Strimmer shrinkage $\lambda = 0.2704$) and **normalized split conformal** prediction intervals.
- **ML Challenger Backend:** `HistGBM (sklearn)` (`HistGradientBoostingRegressor` with squared-error + quantile losses; auto-switches to `lightgbm.LGBMRegressor` if `lightgbm` is installed).
- **Routing Strategy (fit strictly on training data):**
  - `smooth` → 30% `HistGBM` + 30% `StateSpace-UCM` + 20% `ETS` + 20% `SARIMA`
  - `seasonal` → 35% `HistGBM` + 35% `StateSpace-UCM` + 30% `SARIMA`
  - `promo_spiky` → 55% `HistGBM` + 25% `SARIMA` + 20% `StateSpace-UCM`
  - `intermittent` → 45% `TSB` + 35% `SBA` + 20% `HistGBM`
- **Horizon & Target:** $h = 28$ days daily unit sales across **36 SKU×Store bottom series** (`52` hierarchy nodes: Total, Store, Category, Store×Category, SKU×Store).
- **Seed & Reproducibility:** `seed = 42`, pinned in [requirements.txt](../requirements.txt) and [config.yaml](../configs/config.yaml).

## 2. Intended Use & Out-of-Scope Uses
- **Intended:** Automated 4-week-ahead replenishment planning, safety-stock sizing (`q ≈ 0.80` newsvendor quantile), category/store financial roll-ups, and executive risk banding.
- **Out-of-Scope:** Intraday pricing optimization, cold-start new-SKU launches with zero history, or unannounced flash-sale spikes without promo calendar flags.

## 3. Training & Evaluation Data
- **Active Run:** `synthetic_m5_hierarchy_v1` (`2022-01-01` to `2024-12-31`, 1,096 days, 3 stores × 3 categories × 12 SKUs). Includes controlled ground-truth components (trend, weekly + annual Fourier seasonality, promo lift + post-promo pantry-loading dip, 108 POS outage `NaN`s, 3 Dec-25 store closures/store, and 9 intermittent Croston/TSB series averaging `86.2%` zero open days).
- **Pluggable Real Data:** Drop Kaggle M5 CSVs (`sales_train_evaluation.csv`, `calendar.csv`, `sell_prices.csv`) into `data/raw/m5/` and set `dataset.mode: "m5"` in `configs/config.yaml`.

## 4. Measured Performance Summary

| Evaluation | WRMSSE | vs Seasonal Naive | Total MAPE | 80% / 95% Coverage |
|---|---:|---:|---:|---:|
| **4-Fold Rolling CV** (112 days, Q1–Q4 2024) | `0.5782` (SNaive `0.8814`, MA-28 `0.7808`) | **−34.4%** (`DM t=-6.04, p=1.1e-8`) | — | Raw `89.8% / 97.6%` |
| **Untouched 28d Test** (`2024-12-04`..`2024-12-31`) | `0.6772` (SNaive `1.7616`, MA-28 `1.2543`) | **−61.6%** (`DM t=-3.60, p=0.0006`) | **7.8%** (MA-28 `15.6%`, SNaive `24.8%`) | **79.2% / 95.9%** (width `17.49`) |

- **External Benchmark Context:** Published Kaggle M5 Accuracy winning solution scored **~0.52 WRMSSE** (Fold 4 of our synthetic CV reached `0.5213`). Synthetic results are not directly comparable to full 30,490-SKU real M5 data.

## 5. Candid Limitations & Known Diagnostic Findings
1. **Reconciliation Sensitivity to Upper-Level Quality:** On the untouched Dec test, `BottomUp` achieved `0.6073` WRMSSE vs `MinT-shrink` `0.7218` (`0.6772` after exact Dec 25 closure override), `OLS` `1.1409`, and unreconciled `Base` `1.1562` (coherence error `698.3` units). Because upper-level base forecasts used plain univariate `ETS` (missing promo/holiday/Fourier regressors), MinT substantially improved over Base and OLS while still carrying mild upward drag relative to `BottomUp`. Next iteration: upgrade upper-level base models to exogenous `UCM`/`SARIMA`.
2. **Small Residual Bias on `FOODS_001__CA_1` (CUSUM U-Shape):** Stage 8 diagnostics pass Ljung–Box (`LB(7) p=0.252, LB(28) p=0.482`, MA-7 ratio `1.08`), but `CUSUM max=1.86` flags mild mean curvature (`μ = +2.98` units on ~65-unit SKU) due to the Gaussian `log1p` back-transformation proxy (`expm1(mu + 0.5*var)`). Next iteration: apply Duan's non-parametric smearing estimator.
3. **One-Shot Test Power vs `MA-28`:** On the 28-day test, `Oracle-MinT-Conformal` cuts `MA-28` WRMSSE by `−46.0%` (`0.6772` vs `1.2543`), but the 28-day TOTAL-level DM test vs `MA-28` has borderline power (`p_one_sided = 0.052`, `n=28`); on the higher-power 112-day CV, the gain is strongly significant (`p = 7.4e-8`).
4. **Adaptive Drift Monitoring:** Small `n=28` windows inflate naive 10-bin PSI via empty-bin quantization; we use adaptive binning + Jeffreys smoothing and compound confirmation (`(PSI ≥ 0.25 AND KS p < 0.05) OR MASE ≥ 1.25× Ref`). Live Dec test reads **healthy** (`PSI=0.014, KS p=0.850, MASE ratio=1.016×`), while simulated silent rot fires cleanly (`PSI=0.944, KS p=6.1e-6, MASE ratio=1.749×`).
5. **Stockout Censorship & Cannibalization:** Synthetic demand reflects uncensored sales; real retail requires censoring adjustment during historical stockouts and cross-SKU price elasticity terms.
