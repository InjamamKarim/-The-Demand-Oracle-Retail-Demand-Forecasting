# The Demand Oracle — Probabilistic Hierarchical Retail Demand Forecasting

[![Python 3.10](https://img.shields.io/badge/Python-3.10-1B2A41.svg)](requirements.txt)
[![Tests](https://img.shields.io/badge/unit%20tests-12%20passing-0F766E.svg)](tests/test_pipeline.py)
[![Horizon](https://img.shields.io/badge/horizon-28%20days-3730A3.svg)](configs/config.yaml)

> **Executive Pitch Context (portfolio framing):** *"A mid-size e-commerce retailer losing \$2.1M/year to stockouts and markdowns from Excel-based demand planning needs calibrated 4-week-ahead SKU×store forecasts, coherent across planning hierarchies, with automated drift guardrails."*  
> **Transparency Note:** The \$2.1M/year loss scenario and published M5 Accuracy winner score (**~0.52 WRMSSE**) are cited purely as **external context**. Every metric, p-value, coverage rate, and cost delta below is **computed directly by running this repository's reproducible pipeline** on `synthetic_m5_hierarchy_v1` (with a pluggable drop-in loader for real Kaggle M5 CSVs).

---

## Measured Headline Results

| Metric | 4-Fold Rolling CV (112 days, Q1–Q4 2024) | Untouched Final 28d Test (`2024-12-04`..`2024-12-31`) |
|---|---|---|
| **WRMSSE — `Oracle-Router` / `Oracle-MinT-Conformal`** | **`0.5782`** *(Fold 4: `0.5213`)* | **`0.6772`** |
| WRMSSE — `SeasonalNaive` (`s=7` benchmark) | `0.8814` (**−34.4%** error cut) | `1.7616` (**−61.6%** error cut) |
| WRMSSE — `MA-28` (trailing-average proxy) | `0.7808` (**−26.0%** error cut) | `1.2543` (**−46.0%** error cut) |
| **Diebold–Mariano (vs `SeasonalNaive`, HLN + HAC)** | `t = −6.04`, **`p = 1.1 × 10⁻⁸`** | `t = −3.60`, **`p = 0.0006`** |
| **Diebold–Mariano (vs `MA-28`, HLN + HAC)** | `t = −5.61`, **`p = 7.4 × 10⁻⁸`** | `t = −1.68`, `p = 0.052` *(low power, n=28)* |
| **SKU Win Rate vs `SeasonalNaive`** | **86.1%** *(31/36; **72.2%** BH-FDR `q < 0.05`)* | **83.3%** *(30/36)* |
| **Total-Level MAPE** | — | **7.8%** *(vs `MA-28` 15.6%, `SNaive` 24.8%)* |
| **80% / 95% Interval Coverage (Split Conformal)** | Raw: `89.8% / 97.6%` | **79.2% / 95.9%** *(22.3% narrower 80% bands!)* |
| **28-Day Newsvendor Cost (`q = 0.80`)** | `\$14,358` *(vs `SNaive` \$24,238)* | **\$14,843** *(vs `SNaive` \$25,597, `MA-28` \$19,226)* |
| **Scaled Annualized Savings (this 3-store, 36-SKU slice)** | — | **\$140,181/yr** vs `SNaive` · **\$57,134/yr** vs `MA-28` |
| **Active ML Challenger Backend** | `HistGBM (sklearn)` *(auto-uses `lightgbm` if installed)* | `HistGBM (sklearn)` |

> **Executive Deliverable:** [reports/before_after_executive_brief.pdf](reports/before_after_executive_brief.pdf) (1-page Before/After brief with calibrated last-quarter fan chart and candid *"What could go wrong"* risks).  
> **Interactive Ops Dashboard:** [dashboard/monitoring_dashboard.html](dashboard/monitoring_dashboard.html) (Plotly forecast-vs-actual, PSI drift, rolling MASE trigger, SKU drilldown).

---

## Key Visuals

### Model Ladder & Regime Specialization
![Model Ladder Scorecard](reports/figures/stage10_final_scorecard.png)

### Reconciliation, Split Conformal Coverage & Per-SKU DM Wins
![Reconciliation and Conformal](reports/figures/stage11_reconciliation_and_conformal.png)

### Theoretical Depth Proofs (`ETS ≡ ARIMA ≡ UCM`, Hurwicz Bias, HAC SEs, Fourier Leakage Trap)
![Theory Proofs](reports/figures/theory_senior_proofs.png)

### Production Architecture & Drift Monitoring
![Architecture Diagram](reports/figures/stage11_architecture_diagram.png)
![Drift Monitor](reports/figures/stage11_drift_monitor.png)

---

## Full 12-Stage Pipeline Map

| Stage | Module / Artifact | Highlights |
|---|---|---|
| **1. Framing** | [docs/problem_charter.md](docs/problem_charter.md) | $h=28$, WRMSSE + pinball/CRPS, newsvendor $q^* = 0.45 / (0.45+0.12) \approx 0.79$, M5 ~0.52 context |
| **2. Audit** | [src/audit.py](src/audit.py) → [data_quality_audit.csv](artifacts/tables/data_quality_audit.csv) | 1,096 regular days, 0 gaps, 0 negative sales, 108 POS outage `NaN`s vs 3 scheduled Dec-25 closures/store, 125/160 MAD outliers promo-explained, 86.2% mean zero rate on intermittent SKUs |
| **3. EDA** | [src/eda.py](src/eda.py) → [stage3_eda_4panel.png](reports/figures/stage3_eda_4panel.png) | Robust STL, ACF/PACF grid across regimes, DOW×Month heatmap, zero-inflation + Syntetos–Boylan `ADI–CV²` map |
| **4. Preprocess** | [src/preprocess.py](src/preprocess.py) | Train-only Kalman smoother (`MAE 5.52 vs 6.70` linear, **−17.6%**), `log1p` + Jensen correction, train-anchored annual Fourier (`K=3`), unsupervised demand clustering |
| **5. Stationarity** | [src/stationarity.py](src/stationarity.py) → [stationarity_and_autoarima.csv](artifacts/tables/stationarity_and_autoarima.csv) | Joint ADF + KPSS across all 36 series (27 stationary, 7 inconclusive, 2 unit-root) + Hyndman–Khandakar AICc cluster orders |
| **6. Candidates** | [src/models/](src/models/) | `MA-7`, `MA-28`, `SeasonalNaive`, `Croston`, `SBA`, `TSB`, `ETS(A,A,A)`, `AR-Ridge`, cluster `ARIMA`, `SARIMA(s=7)+Fourier`, `StateSpace-UCM` (Kalman), global purged `HistGBM/LightGBM`, `Oracle-Router` |
| **7. Estimation** | [estimation_and_diagnostics.ipynb](notebooks/estimation_and_diagnostics.ipynb) | Executed walkthrough: Kalman imputation, joint ADF+KPSS, ETS≡ARIMA(0,1,1)≡UCM, AR(7) HAC vs OLS, Hurwicz Monte Carlo, two-stage Ridge+MLE SARIMA/UCM, purged panel check |
| **8. Diagnostics** | [src/diagnostics.py](src/diagnostics.py) → [smooth](reports/figures/stage8_diagnostics_smooth.png) · [promo](reports/figures/stage8_diagnostics_promo_spiky.png) · [intermittent](reports/figures/stage8_diagnostics_intermittent.png) | Ljung–Box (`LB(7)/LB(28)`), ARCH-LM, residual ACF, CUSUM stability, **MA-7 of residuals** white-noise ratio |
| **9. Validation** | [src/validation.py](src/validation.py) → [stage9_cv_backtest_summary.csv](artifacts/tables/stage9_cv_backtest_summary.csv) | 4-fold rolling CV ($h=28$), explicit purge-gap=28 check (`stage9_purge_gap_check.json`), HLN+HAC DM tests & BH-FDR across 36 SKUs |
| **10. Test** | [stage10_final_test_scorecard.csv](artifacts/tables/stage10_final_test_scorecard.csv) | One-shot untouched Dec 4–31, 2024 evaluation + Split Conformal & CQR comparison (`stage10_conformal_coverage.csv`) |
| **11. Deployment** | [src/reconciliation.py](src/reconciliation.py), [src/monitoring.py](src/monitoring.py), [docs/architecture.md](docs/architecture.md) | `MinT-shrink` (exact coherence `err = 0.0` vs unreconciled `698.3`), adaptive PSI + KS + rolling MASE trigger (live: healthy `PSI=0.014`; sim. rot: fired `PSI=0.944`) |
| **12. Docs** | [README.md](README.md), [docs/model_card.md](docs/model_card.md), [requirements.txt](requirements.txt) | Full reproducibility, candid limitations, pluggable M5 loader |

---

## Theoretical Highlights Verified Numerically

- **01 Moving Average as a Diagnostic:** On `FOODS_001__CA_1`, `MA-7` of residuals drops from `1.20` (`ETS`, unmodeled promo signal) down to `1.07–1.08` (`SARIMA` / `Oracle-Router`), visually confirming near-white-noise errors (`LB(28) p = 0.482`).
- **02 ETS ≡ ARIMA ≡ State Space Unification:** On `FOODS_001__CA_1`, `ETS(A,N,N)` ($\alpha = 0.040$), `ARIMA(0,1,1)` ($1+\theta = 0.041$), and Local Level UCM (steady-state Kalman gain $K = 0.041$) produce flat forecasts agreeing within `0.15` units (and `0.0000` when forcing exact $\theta = \alpha - 1$).
- **03 Hurwicz Small-Sample Bias & HAC SEs:** Monte Carlo ($\phi = 0.85$, 400 reps) tracks Marriott–Pope bias `−(1+3φ)/T` closely (`−0.153` empirical vs `−0.142` theory at $T=25$). Under serially correlated `AR(1)` errors ($\rho=0.7$), naive OLS 95% CI coverage collapses to **`72.0%–77.7%`** while **Newey–West HAC** climbs cleanly to **`91.7%`** at $T=500$.
- **04 Intermittent Demand (Croston / SBA / TSB):** On `HOUSEHOLD_004__CA_1`, zero-inflated `SeasonalNaive` fails Ljung–Box (`p=0.000`) while compound Bernoulli–NegBin `TSB` / `SBA` pass cleanly (`LB(28) p = 0.368`, `MA-7 ratio = 0.92`) with proper non-negative zero-mass prediction bands.
- **06 Fourier vs Seasonal Differencing & Leakage Trap:** `K=3` annual harmonics take **6 parameters** instead of losing **365 observations** to $D=1, s=365$. Fitting Fourier regression on full data instead of train-only creates **`+4.4%` optimistic RMSE leakage bias** on `FOODS_003__CA_1`.

---

## Reproducibility & Using Real Kaggle M5 Data

```bash
# 1. Run unit & integration test suite (12 checks: coherence, zero leakage, conformal, DM, WRMSSE, drift)
make test

# 2. Reproduce entire Stages 1-11 pipeline, figures, dashboard, and Before/After PDF (seed=42)
make pipeline

# 3. Rebuild and execute Stage 7 Jupyter notebook
make notebook
```

To switch from the synthetic M5-schema dataset to **real Kaggle M5 Walmart data**:
1. Place `sales_train_evaluation.csv`, `calendar.csv`, and `sell_prices.csv` under `data/raw/m5/`.
2. Set `dataset.mode: "m5"` in [configs/config.yaml](configs/config.yaml).
3. Run `make pipeline` — the entire hierarchy, clustering, reconciliation, conformal, and monitoring pipeline stays identical.

*(Optional)* Install `lightgbm>=4.0.0` to automatically switch the ML challenger from `HistGBM (sklearn)` to native `LightGBM`.

---

## Candid Notes & Next Iterations
- **Reconciliation:** On the untouched Dec test, `BottomUp` (`0.6073`) edged `MinT-shrink` (`0.7218`; `0.6772` after exact Dec-25 closure override) because upper-level base forecasts used univariate `ETS` lacking holiday/promo features — both dramatically outperformed unreconciled `Base` (`1.1562`, coherence gap `698.3` units) and `OLS` (`1.1409`).
- **Full Model Card & Risks:** See [docs/model_card.md](docs/model_card.md) for residual bias (`CUSUM` U-shape on `log1p` back-transform), test-window DM power, and production stockout-censorship caveats.

### Suggested Next Steps
1. Drop real Kaggle M5 CSVs into `data/raw/m5/` and flip `dataset.mode: "m5"` in [configs/config.yaml](configs/config.yaml) to benchmark directly against real Walmart demand.
2. Upgrade upper-level base models in [src/reconciliation.py](src/reconciliation.py) to exogenous `UCM`/`SARIMA` and replace Gaussian `log1p` bias correction with Duan's smearing estimator.
