# Model Card — The Demand Oracle (v2.0 · Real Walmart M5)

## 1. Model Details
- **System:** `Oracle-MinT-Conformal` — cluster-routed probabilistic forecasting ensemble with **MinT-shrink** hierarchical reconciliation (Schäfer–Strimmer shrinkage `λ = 0.1863`, exogenous `StateSpace-UCM` upper models) and **normalized split conformal** prediction intervals.
- **ML Challenger Backend:** `HistGBM (sklearn)` (`HistGradientBoostingRegressor` squared-error + quantile losses; auto-switches to `lightgbm.LGBMRegressor` if installed).
- **Log Back-Transform & Stability:** Duan's (1983) trimmed non-parametric smearing (`E[exp(e)]` clipped to `[0.92, 1.22]` on 2–98% trimmed residuals) + `dow` dummies in two-stage Ridge+MLE + raw-scale damped `ETS` + AR(1) local-level `StateSpace-UCM` (eliminates stockout-rebound overshoots).
- **Routing Strategy (fit strictly on training data):**
  - `smooth` → 30% `HistGBM` + 30% `StateSpace-UCM` + 20% `ETS` + 20% `SARIMA`
  - `seasonal` → 35% `HistGBM` + 35% `StateSpace-UCM` + 30% `SARIMA`
  - `promo_spiky` → 55% `HistGBM` + 25% `SARIMA` + 20% `StateSpace-UCM`
  - `intermittent` → 45% `TSB` + 35% `SBA` + 20% `HistGBM`
- **Horizon & Hierarchy:** `h = 28` days daily unit sales, 36 SKU×Store bottom series / 52 total nodes (`Total`, `Store`, `Category`, `Store×Category`, `SKU×Store`).

## 2. Dataset & Licensing
- **Source:** Real **Walmart M5 Forecasting Accuracy dataset**, [Zenodo DOI `10.5281/zenodo.12636070`](https://zenodo.org/records/12636070), **CC BY 4.0** (free, open reuse with attribution; 439 MB uncompressed, `data/raw/m5/` git-ignored).
- **Window:** `d_846`–`d_1941` (`2013-05-23` to `2016-05-22`, 1,096 days). Exact official M5 evaluation horizon (`2016-04-25` to `2016-05-22`) held out strictly untouched.
- **Features:** Unit sales, sell prices, causal 4%-drop promo proxy, state-specific `snap_CA` / `snap_TX`, M5 event types (`National`, `Cultural`, `Sporting`), `dow` dummies, annual Fourier (`K=3`).

## 3. Measured Performance Summary

| Evaluation | WRMSSE | vs `SeasonalNaive` | vs `MA-28` | 80% / 95% Coverage |
|---|---:|---:|---:|---:|
| **4-Fold Rolling CV** (May 2015–Mar 2016, 112d) | **`0.8233`** (`ETS` `0.9248`, `HistGBM` `0.8451`) | **−22.7%** (`DM p = 0.040`, wins **88.9%** SKUs) | **−17.7%** (`DM p = 0.00013`) | Raw `79.5% / 90.4%` |
| **Official M5 28d Test** (`2016-04-25`–`2016-05-22`) | **`0.7715`** (`ETS` **`0.5959`**, `SNaive` `0.7111`) | +8.5% on `TOTAL` surge *(wins **86.1%** SKUs; safe MAPE `60.9%` vs `92.2%`; cost **−29.8%**)* | **−21.8%** (`DM p = 0.042`) | **84.5% / 96.9%** *(width `20.25` vs raw `25.71`)* |

- **Reconciliation (`stage11_reconciliation_comparison.csv`):** `Base` `0.7214` (incoherent by `83.2` units) | `BottomUp` `0.8389` (`err = 0.0`) | `OLS` `0.7238` (`err = 0.0`) | **`MinT-shrink`** (`λ = 0.186`) **`0.7715`** (`err = 0.0`, beats `BottomUp` by **−8.0%**).

## 4. Candid Limitations & Known Findings
1. **May 2016 Spring/SNAP Level Shift (Live Drift Fired!):** In the untouched final 28 days, real Walmart total sales rose to `531.0`/day vs `460.4`/day predicted (`mean resid = +70.6` vs prior 63d `−12.7`). The drift monitor correctly fired (`PSI = 1.389, KS p = 2.2e-6, retrain = True`).
2. **Router Weight Lag Behind `ETS` on Final Test:** Raw-scale damped `ETS` alone achieved `0.5959` WRMSSE on the final 28d test (`88.9%` SKU wins, `7.8%` total MAPE), outperforming `Oracle-Router` (`0.8389`) and `Oracle-MinT-Conformal` (`0.7715`). Router weights were *not* retuned on the test set; use nested CV stacking in v2.1.
3. **Stockout Censorship & Promo Proxy:** Real M5 records `0` sales during stockouts (censored demand), and promo flags are inferred from `>= 4%` causal price drops rather than official Walmart ad/display feeds.
4. **Slice Scope:** Evaluates 36 stratified SKUs across 3 stores (out of 30,490 × 10 = 304,900 full M5 series); annualized cost savings (`\$15,919/yr` vs `SNaive`) apply strictly to this 36-SKU slice using configured unit-price cost proxies (`12%` hold / `45%` stockout).
5. **Residual Autocorrelation:** On `FOODS_3_120__CA_1`, `Oracle-Router` achieves stable CUSUM (`0.94`) and clean `MA-7` noise ratio (`1.08`), though mild heteroskedasticity remains (`ARCH-LM p = 0.000`).
