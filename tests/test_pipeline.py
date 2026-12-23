"""Unit & integration test suite verifying mathematical rigor, zero leakage, coherence, and statistical checks."""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from src.conformal import NormalizedSplitConformal, conformal_quantile
from src.data import aggregate_hierarchy, generate_synthetic_m5
from src.metrics import compute_wrmsse, pinball_loss, rmsse_series
from src.models.intermittent import fit_predict_intermittent
from src.models.ml_challenger import _build_panel_features
from src.monitoring import compute_psi, evaluate_drift
from src.preprocess import TrainOnlyPreprocessor
from src.reconciliation import reconcile_forecasts, schafer_strimmer_shrinkage
from src.stats_tests import benjamini_hochberg, diebold_mariano_test
from src.theory_proofs import prove_ets_arima_statespace_equivalence


class TestDemandOracle(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.ds = generate_synthetic_m5(n_days=400, seed=7)

    def test_hierarchy_summing_matrix_and_aggregation(self) -> None:
        S = self.ds.hierarchy.S
        n_all = len(self.ds.hierarchy.all_ids)
        n_bot = len(self.ds.hierarchy.bottom_ids)
        self.assertEqual(S.shape, (n_all, n_bot))
        self.assertEqual(np.linalg.matrix_rank(S), n_bot)
        # Bottom rows must be exact identity
        np.testing.assert_allclose(S[-n_bot:, :], np.eye(n_bot))
        # Total row sums all bottom sales
        total_calc = self.ds.bottom_sales.iloc[0].fillna(0.0).sum()
        self.assertAlmostEqual(float(self.ds.all_sales["TOTAL"].iloc[0]), float(total_calc), places=6)

    def test_train_only_preprocessor_no_future_leakage(self) -> None:
        prep1 = TrainOnlyPreprocessor()
        prep1.fit_transform_bottom(self.ds.bottom_sales, self.ds.prices, self.ds.promos, self.ds.calendar, train_end_idx=250)

        # Mutate future sales & prices wildly after index 250 — fit statistics MUST be bit-identical!
        sales_mut = self.ds.bottom_sales.copy()
        prices_mut = self.ds.prices.copy()
        sales_mut.iloc[250:] = 99999.0
        prices_mut.iloc[250:] = 9999.0

        prep2 = TrainOnlyPreprocessor()
        prep2.fit_transform_bottom(sales_mut, prices_mut, self.ds.promos, self.ds.calendar, train_end_idx=250)
        self.assertEqual(prep1.price_means_, prep2.price_means_)
        self.assertEqual(prep1.price_stds_, prep2.price_stds_)
        self.assertEqual(prep1.clusters_, prep2.clusters_)

    def test_ml_panel_purging_enforces_cutoff(self) -> None:
        sales = self.ds.bottom_sales.fillna(0.0).to_numpy(dtype=float)
        prices = self.ds.prices.to_numpy(dtype=float)
        promos = self.ds.promos.to_numpy(dtype=float)
        cutoff = 260
        X_tr, _, _, taus = _build_panel_features(
            sales_mat=sales,
            prices_mat=prices,
            promos_mat=promos,
            calendar=self.ds.calendar,
            meta=self.ds.meta,
            origin_date=self.ds.dates[0],
            price_means=np.mean(prices[:cutoff], axis=0),
            horizon_max=28,
            train_end_idx=cutoff,
            is_inference=False,
        )
        X_te, _, _, _ = _build_panel_features(
            sales_mat=sales,
            prices_mat=prices,
            promos_mat=promos,
            calendar=self.ds.calendar,
            meta=self.ds.meta,
            origin_date=self.ds.dates[0],
            price_means=np.mean(prices[:cutoff], axis=0),
            horizon_max=28,
            target_start_idx=cutoff,
            target_end_idx=cutoff + 28,
            is_inference=True,
        )
        self.assertTrue(np.all(taus < cutoff), "Found training target leaking past cutoff!")
        self.assertEqual(X_tr.shape[1], X_te.shape[1], "Train/inference feature count mismatch!")

    def test_ets_arima_ucm_equivalence(self) -> None:
        rng = np.random.default_rng(12)
        # Simulated IMA(1,1) / local-level process
        n = 300
        eps = rng.normal(0.0, 1.0, size=n)
        y = np.zeros(n)
        y[0] = 50.0
        theta = -0.6
        for t in range(1, n):
            y[t] = y[t - 1] + eps[t] + theta * eps[t - 1]
        eq = prove_ets_arima_statespace_equivalence(y, h=14)
        self.assertLess(eq["max_abs_diff_ets_vs_arima_mle"], 0.5)
        self.assertLess(eq["max_abs_diff_ets_vs_ucm"], 0.5)
        self.assertTrue(eq["horizon_flat_check"])

    def test_mint_reconciliation_coherence_and_pd(self) -> None:
        rng = np.random.default_rng(3)
        n_all = len(self.ds.hierarchy.all_ids)
        resids = rng.normal(0.0, 2.0, size=(120, n_all))
        W, lam = schafer_strimmer_shrinkage(resids)
        self.assertGreaterEqual(lam, 0.0)
        self.assertLessEqual(lam, 1.0)
        self.assertGreater(float(np.min(np.linalg.eigvalsh(W))), 0.0)

        # Deliberately incoherent base forecast matrix
        base = pd.DataFrame(rng.uniform(5.0, 20.0, size=(14, n_all)), columns=self.ds.hierarchy.all_ids)
        for method in ("BottomUp", "OLS", "MinT-shrink"):
            rec, cerr = reconcile_forecasts(base, self.ds.hierarchy, method=method, W=W, enforce_nonneg=True)
            self.assertLess(cerr, 1e-9, f"{method} violated coherence!")
            self.assertTrue((rec.to_numpy() >= 0.0).all())

    def test_wrmsse_zero_on_perfect_forecast(self) -> None:
        all_tr = aggregate_hierarchy(self.ds.bottom_sales.iloc[:350].fillna(0.0), self.ds.hierarchy)
        all_te = aggregate_hierarchy(self.ds.bottom_sales.iloc[350:378].fillna(0.0), self.ds.hierarchy)
        wr, _ = compute_wrmsse(all_tr, all_te, all_te, self.ds.prices.iloc[:350], self.ds.hierarchy)
        self.assertAlmostEqual(wr, 0.0, places=10)
        self.assertAlmostEqual(rmsse_series(np.arange(1, 50, dtype=float), np.array([50.0]), np.array([49.0])), 1.0, places=6)

    def test_split_conformal_finite_sample_coverage(self) -> None:
        rng = np.random.default_rng(99)
        y_cal = rng.normal(10.0, 2.0, size=600)
        yh_cal = np.full(600, 10.0)
        sd_cal = np.full(600, 2.0)
        sc = NormalizedSplitConformal(alphas=(0.20, 0.05)).fit(y_cal, yh_cal, sd_cal)

        y_te = rng.normal(10.0, 2.0, size=1000)
        lo, hi = sc.predict_interval(np.full(1000, 10.0), np.full(1000, 2.0), alpha=0.20)
        cov = float(np.mean((y_te >= lo) & (y_te <= hi)))
        self.assertGreater(cov, 0.76)
        self.assertLess(cov, 0.85)
        self.assertGreater(conformal_quantile(np.array([1.0, 2.0, 3.0]), 0.20), 2.0)

    def test_intermittent_methods_and_tsb_obsolescence(self) -> None:
        y = np.array([0, 0, 3, 0, 0, 2, 0, 0, 4] * 10 + [0] * 35, dtype=float)
        r_c = fit_predict_intermittent(y, "Croston", h=14)
        r_s = fit_predict_intermittent(y, "SBA", h=14)
        r_t = fit_predict_intermittent(y, "TSB", h=14)
        self.assertTrue((r_c.mean >= 0).all())
        # SBA applies (1 - alpha/2) shrinkage below Croston
        self.assertLess(r_s.mean[0], r_c.mean[0])
        # TSB decays probability on trailing zero streak -> strictly below Croston
        self.assertLess(r_t.mean[0], r_c.mean[0])

    def test_diebold_mariano_and_bh_fdr(self) -> None:
        rng = np.random.default_rng(1)
        e_good = rng.normal(0.0, 1.0, size=120)
        e_bad = rng.normal(0.0, 3.5, size=120)
        dm = diebold_mariano_test(e_good, e_bad, h=7, loss="abs")
        self.assertLess(dm["dm_stat"], -3.0)
        self.assertLess(dm["p_model_better"], 0.005)
        qs = benjamini_hochberg(np.array([0.001, 0.02, 0.5]))
        self.assertTrue(np.all(np.diff(qs) >= -1e-12))

    def test_drift_monitor_trigger(self) -> None:
        rng = np.random.default_rng(5)
        ref = rng.normal(0.0, 1.0, size=400)
        same = rng.normal(0.0, 1.0, size=150)
        shifted = rng.normal(1.8, 1.8, size=150)
        self.assertLess(compute_psi(ref, same), 0.15)
        ev_ok = evaluate_drift(ref, same, ref_mase=0.80, cur_mase=0.82)
        ev_rot = evaluate_drift(ref, shifted, ref_mase=0.80, cur_mase=1.40)
        self.assertFalse(ev_ok["retrain_triggered"])
        self.assertTrue(ev_rot["retrain_triggered"])

    def test_pinball_loss_basic(self) -> None:
        self.assertAlmostEqual(pinball_loss(np.array([10.0]), np.array([10.0]), 0.8), 0.0)
        self.assertAlmostEqual(pinball_loss(np.array([10.0]), np.array([8.0]), 0.8), 1.6)
        self.assertAlmostEqual(pinball_loss(np.array([10.0]), np.array([12.0]), 0.8), 0.4)

    def test_classical_exog_none_shapes(self) -> None:
        from src.models.classical import fit_predict_arima, fit_predict_sarima, fit_predict_ucm

        y = np.maximum(np.sin(np.arange(120) * 2 * np.pi / 7.0) + 5.0, 0.0)
        for fn in (
            lambda: fit_predict_arima(y, None, None, order=(1, 0, 1), h=14),
            lambda: fit_predict_sarima(y, None, None, order=(1, 0, 0), seasonal_order=(0, 0, 0, 7), h=14),
            lambda: fit_predict_ucm(y, None, None, h=14),
        ):
            r = fn()
            self.assertEqual(r.mean.shape, (14,))
            self.assertTrue(np.all(np.isfinite(r.mean)))


if __name__ == "__main__":
    unittest.main()
