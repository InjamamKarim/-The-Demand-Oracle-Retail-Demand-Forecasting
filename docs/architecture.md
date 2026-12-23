# Stage 11 · Production Architecture & Monitoring Design

The Demand Oracle separates **offline model selection / calibration**, **monthly scheduled batch scoring**, and **continuous drift monitoring** so accuracy cannot silently rot.

```mermaid
flowchart LR
    A["1. Ingest & Audit<br/>(POS, Prices, Promo, Calendar)<br/>Timestamp & Closure Checks"] --> B["2. Train-Only Prep<br/>Kalman Outage Impute<br/>log1p + Annual Fourier (K=3)<br/>SBC Demand Clustering"]
    B --> C["3. Regime-Routed Forecasters<br/>Smooth: UCM / ETS / GBDT<br/>Seasonal: UCM / SARIMA / GBDT<br/>Promo: GBDT / SARIMAX<br/>Intermittent: TSB / SBA"]
    C --> D["4. MinT-Shrink Reconcile<br/>Total → Store → Category<br/>→ Store×Cat → SKU×Store<br/>Non-neg + Exact Coherence"]
    D --> E["5. Split Conformal / CQR<br/>Rolling Last-Year Residuals<br/>Calibrated 80% & 95% Bands"]
    E --> F["6. Serving & Decisions<br/>Newsvendor Qty (q=0.80)<br/>Parquet / Plotly Dashboard<br/>Exec Before/After PDF"]

    F --> G["Weekly Drift Monitor<br/>Residual PSI · 2-Sample KS<br/>Rolling MASE / Ref · Coverage"]
    G --> H{"Trigger?<br/>PSI ≥ 0.25 or<br/>MASE ≥ 1.25× Ref"}
    H -->|Yes or Monthly Cron| I["Shadow Retrain + DM Gate<br/>(Promote iff p < 0.05)"]
    I --> B
    H -->|No| F
```

## Operational Cadence & Guardrails

| Component | Cadence | Threshold / Policy |
|---|---|---|
| **Data Quality Audit** | Daily pre-scoring | Fail hard on negative units, missing calendar keys, or timestamp gaps; mask POS outages for Kalman smoothing (never confuse with Dec 25 closure = 0). |
| **Batch Inference** | Daily or Weekly ($h=28$) | Re-run MinT-shrink + conformal intervals across all 52 hierarchy nodes; enforce `max |S·b - y| < 1e-9`. |
| **Scheduled Retrain** | Monthly | Re-estimate model parameters, update Schäfer–Strimmer shrinkage covariance $W$, refresh conformal calibration pool on trailing 12 months. |
| **Drift Monitor (PSI)** | Weekly | Warn at `PSI ≥ 0.10`; **Retrain Alert** at `PSI ≥ 0.25`. |
| **Drift Monitor (KS & MASE)** | Weekly | Alert on two-sample KS `p < 0.01` paired with rolling `MASE ≥ 1.25 × ref_MASE`, or standalone MASE breach. |
| **Promotion Gate** | Per retrain | Candidate model replaces production only if Diebold–Mariano test passes on shadow rolling window and empirical 80% coverage sits inside `[0.74, 0.86]`. |

See rendered diagram: [stage11_architecture_diagram.png](../reports/figures/stage11_architecture_diagram.png).
