"""End-to-end deterministic pipeline orchestrator for The Demand Oracle (Stages 1–12)."""

from __future__ import annotations

import json
import time

import pandas as pd

from src.audit import run_data_audit
from src.config import FIGURES_DIR, TABLES_DIR, ensure_dirs, load_config
from src.data import load_dataset, save_dataset
from src.diagnostics import make_diagnostic_figure, save_diagnostics_table
from src.eda import make_eda_figure
from src.monitoring import run_drift_simulation
from src.preprocess import evaluate_kalman_imputation_accuracy
from src.reporting import (
    make_architecture_diagram,
    make_before_after_pdf,
    make_interactive_dashboard,
    make_recon_conformal_figure,
    make_scorecard_figure,
)
from src.stationarity import run_stationarity_study
from src.theory_proofs import run_theory_proofs
from src.validation import run_full_validation_and_test


def main() -> None:
    t_all = time.time()
    ensure_dirs()
    cfg = load_config()
    print(f"=== {cfg['project_name']} · Seed {cfg['seed']} · Horizon {cfg['horizon']}d ===")

    # Stage 1–2: Dataset + Audit
    ds = load_dataset(cfg)
    save_dataset(ds)
    audit_df, audit_summary = run_data_audit(ds, save=True)
    print(f"[Audit] {audit_summary['n_bottom_series']} bottom / {audit_summary['n_total_hierarchy_nodes']} total nodes | "
          f"{audit_summary['total_missing_pos_cells']} POS-outage NaNs | {audit_summary['scheduled_closed_days_per_store']} closure days/store")

    # Stage 3: EDA 4-panel figure
    eda_path = make_eda_figure(ds)
    print(f"[EDA] Saved {eda_path.name}")

    # Stage 4: Verify Kalman smoothing recovery on masked POS outages inside train window
    train_end_ref = int(cfg["validation"]["val_starts"][0])
    kf_eval = evaluate_kalman_imputation_accuracy(ds, train_end_idx=len(ds.dates) - 28)
    if len(kf_eval) > 0:
        kf_eval.to_csv(TABLES_DIR / "stage4_kalman_imputation_eval.csv", index=False)
        print(f"[Kalman Impute] Mean MAE: Kalman={kf_eval['kalman_mae'].mean():.2f} vs Linear={kf_eval['linear_mae'].mean():.2f}")

    # Stage 5: Stationarity + auto-ARIMA
    stat_df = run_stationarity_study(ds, train_end_idx=train_end_ref, save=True)
    print(f"[Stationarity] Level verdicts: {stat_df['level_verdict'].value_counts().to_dict()}")

    # Senior theory proofs (ETS≡ARIMA≡UCM, Hurwicz bias + HAC, Fourier leakage trap)
    theory_summary = run_theory_proofs(ds, train_end_idx=900, save=True)
    eq = theory_summary["ets_arima_ucm_equivalence"]
    print(f"[Theory] ETS-ARIMA max|diff|={eq['max_abs_diff_ets_vs_arima_mle']:.4f}, "
          f"Fourier leakage bias={theory_summary['fourier_leakage_trap']['optimistic_leakage_bias_pct']:+.1f}%")

    # Stage 9–10: Full rolling CV, MinT reconciliation, Conformal, DM tests, and One-Shot Test
    val_out = run_full_validation_and_test(ds, cfg)
    headline = val_out["headline"]

    # Stage 8: Residual diagnostics figures per model family (smooth, promo_spiky, intermittent)
    save_diagnostics_table(val_out["diag_rows"])
    for reg, rmap in val_out["diag_resids_by_regime"].items():
        sid = val_out["rep_sids"][reg]
        make_diagnostic_figure(
            rmap, series_id=sid, title_tag=f"{reg.replace('_', ' ').title()} Regime",
            out_path=FIGURES_DIR / f"stage8_diagnostics_{reg}.png",
        )
    print("[Diagnostics] Saved Stage 8 diagnostic figures & table")

    # Stage 11: Drift monitoring & automated retrain trigger
    drift_summary = run_drift_simulation(
        ref_residuals=val_out["ref_residuals_cv"],
        test_residuals=val_out["test_residuals_tot"],
        ref_mase=val_out["ref_mase_cv"],
        test_mase=val_out["test_mase"],
        cfg_mon=cfg["monitoring"],
        seed=int(cfg["seed"]),
        save=True,
    )
    print(f"[Monitor] Live PSI={drift_summary['live_test_monitor']['psi']:.3f} "
          f"(retrain={drift_summary['live_test_monitor']['retrain_triggered']}) | "
          f"Sim. rot PSI={drift_summary['simulated_silent_rot_stress_test']['psi']:.2f} "
          f"(retrain={drift_summary['simulated_silent_rot_stress_test']['retrain_triggered']})")

    # Visuals, Executive Before/After PDF, Interactive Dashboard
    make_scorecard_figure(val_out["cv_summary"], val_out["test_df"], val_out["regime_df"], headline)
    make_recon_conformal_figure(val_out["recon_df"], val_out["conformal_df"], val_out["sku_dm"])
    make_architecture_diagram()
    pdf_path = make_before_after_pdf(ds, headline, val_out["last_quarter_df"], drift_summary)
    dash_path = make_interactive_dashboard(val_out["last_quarter_df"], val_out["sku_test_df"], drift_summary, headline)

    print("\n=== HEADLINE MEASURED RESULTS ===")
    print(json.dumps(headline, indent=2))
    print(f"\nPDF: {pdf_path}")
    print(f"Dashboard: {dash_path}")
    print(f"Total pipeline runtime: {time.time() - t_all:.1f}s")


if __name__ == "__main__":
    main()
