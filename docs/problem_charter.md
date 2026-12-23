# Stage 1 · Problem Charter — The Demand Oracle

**Project:** Probabilistic Hierarchical Retail Demand Forecasting  
**Horizon:** $h = 28$ days (4-week rolling replenishment cycle)  
**Target:** Daily unit sales per SKU × Store ($y_{i,t} \ge 0$, integer count)  
**Hierarchy:** 5 levels — `Total` (1) → `Store` (3) → `Category` (3) → `Store × Category` (9) → `SKU × Store` (36 bottom series; **52 total nodes**)  
**Primary Metric:** **WRMSSE** (M5 dollar-revenue-weighted, hierarchical scaled RMSSE; equal weight per hierarchy level)  
**Probabilistic Metrics:** **Pinball loss** ($q \in \{0.10, 0.50, 0.90\}$), **CRPS**, and **empirical 80% / 95% interval coverage**  
**Secondary Point Metrics:** MASE (seasonal $s=7$ denominator), sMAPE, WAPE, and safe MAPE (open nonzero days only — standard MAPE explodes on zero-demand intermittent SKUs)

---

## 1. Business Decision & Cost Asymmetry

A mid-size multi-store retailer making replenishment decisions from trailing averages (Excel + gut feel) faces **asymmetric error costs**:

| Error Type | Operational Consequence | Cost Proxy (Config) |
|---|---|---|
| **Under-forecast (stockout)** | Lost gross margin, abandoned carts, customer churn | `45%` of unit price per stocked-out unit |
| **Over-forecast (excess / markdown)** | Capital tied up, storage, end-of-season clearance | `12%` of unit price per over-ordered unit |

Under a standard **newsvendor** framing, the cost-optimal replenishment order quantile is:
$$q^* = \frac{c_u}{c_u + c_o} = \frac{0.45}{0.45 + 0.12} \approx 0.789 \approx 0.80$$

That directly motivates forecasting the **entire predictive distribution** (specifically calibrated 80% and 95% prediction intervals via split conformal prediction) rather than a single point mean.

> **Portfolio Framing vs. Measured Data Note:** The pitch scenario (*"\$2.1M/year lost to stockouts and markdowns"*) and the published Kaggle M5 Accuracy winning score (**~0.52 WRMSSE**, Makridakis et al. 2022) serve strictly as **external benchmark context**. All reported error reductions, p-values, coverage rates, and inventory-cost deltas in this repository are **computed directly from the reproducible pipeline run** — never hardcoded.

---

## 2. Forecasting Requirements & Constraints

1. **Zero Data Leakage:** All imputers (Kalman smoother), scalers (`log1p`, price z-scores), annual Fourier origins, demand clusters, and conformal quantiles fit strictly inside the training / pre-test history. For global ML models, every `(origin, target)` training pair satisfies `target_date < train_end_date`.
2. **Coherence Across Planning Levels:** Merchandising (category), regional ops (store), finance (total), and store replenishment (SKU) must consume **mutually consistent** forecasts (`S · bottom = upper`, max numerical error $< 10^{-9}$) via **MinT-shrink** reconciliation.
3. **Intermittent Demand Fidelity:** Zero-inflated SKUs (ADI $\ge 1.32$) cannot be modeled with naive Gaussian ARIMA; they route to **Croston / SBA / TSB** with compound Bernoulli–Negative-Binomial predictive distributions.
4. **Statistical Rigor:** Comparisons against the industry-standard `SeasonalNaive` ($s=7$) baseline use **Diebold–Mariano tests** with Harvey–Leybourne–Newbold small-sample adjustment, Newey–West HAC variance (for $h=28$ overlapping error autocorrelation), and Benjamini–Hochberg FDR correction across the 36 SKUs.
5. **Lifecycle Safety:** Production deployment specifies monthly scheduled retraining backed by weekly residual **PSI**, two-sample **KS tests**, and **rolling MASE** triggers to prevent silent model rot.

---

## 3. Validation Design

- **Dataset Timeline:** Real **Walmart M5 Forecasting Accuracy dataset** (CC BY 4.0, Zenodo DOI `10.5281/zenodo.12636070`), slice `d_846`–`d_1941` (`2013-05-23` to `2016-05-22`, 1,096 days — 3 full annual cycles). Unit tests use a fast built-in synthetic fixture (`generate_synthetic_m5`).
- **4-Fold Rolling-Origin CV (pre-test year):** Non-overlapping 28-day quarterly blocks inside `[732, 1033)` covering May 2015 – Mar 2016.
- **Explicit 28-Day Purge / Embargo Audit:** Separate check verifying zero overlapping-target leakage for direct multi-horizon ML and quantifying forecast shift under a 28-day operational reporting embargo ($h=28 \rightarrow h=56$).
- **Split Conformal Calibration:** Out-of-sample residuals collected strictly prior to test (`[732, 1033)`), yielding finite-sample distribution-free 80% and 95% bands.
- **One-Shot Untouched Test:** Exact official Kaggle M5 evaluation window (`d_1914`–`d_1941`, **`2016-04-25` to `2016-05-22`**), touched exactly once for final scorecard reporting.
