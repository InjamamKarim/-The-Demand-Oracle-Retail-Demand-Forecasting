"""Split Conformal Prediction (finite-sample distribution-free coverage) for forecasting intervals.

Supports locally-normalized (adaptive) absolute residual conformal bands AND
Conformalized Quantile Regression (CQR, Romano et al. 2019).
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np


def conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """Exact finite-sample split-conformal quantile ceil((n+1)*(1-alpha))/n."""
    s = np.asarray(scores, dtype=float)
    s = s[np.isfinite(s)]
    n = len(s)
    if n == 0:
        return 1.281552 if alpha == 0.20 else 1.959964
    level = min(np.ceil((n + 1.0) * (1.0 - alpha)) / n, 1.0)
    return float(np.quantile(s, level, method="higher" if hasattr(np, "quantile") else "linear"))


class NormalizedSplitConformal:
    """Distribution-free split conformal calibrator using |y - y_hat| / max(sigma_hat, eps)."""

    def __init__(self, alphas: Tuple[float, ...] = (0.20, 0.05), min_sigma: float = 0.25):
        self.alphas = alphas
        self.min_sigma = min_sigma
        self.q_global_: Dict[float, float] = {}
        self.q_by_group_: Dict[str, Dict[float, float]] = {}

    def fit(
        self,
        y_cal: np.ndarray,
        yhat_cal: np.ndarray,
        sigma_cal: np.ndarray,
        groups: np.ndarray | None = None,
    ) -> "NormalizedSplitConformal":
        scores = np.abs(np.asarray(y_cal) - np.asarray(yhat_cal)) / np.maximum(np.asarray(sigma_cal), self.min_sigma)
        for alpha in self.alphas:
            self.q_global_[alpha] = conformal_quantile(scores, alpha)
        if groups is not None:
            for g in np.unique(groups):
                mask = groups == g
                if int(mask.sum()) >= 25:
                    self.q_by_group_[str(g)] = {alpha: conformal_quantile(scores[mask], alpha) for alpha in self.alphas}
                else:
                    self.q_by_group_[str(g)] = dict(self.q_global_)
        return self

    def predict_interval(
        self,
        yhat: np.ndarray,
        sigma: np.ndarray,
        alpha: float = 0.20,
        group: str | None = None,
        clip_zero: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray]:
        if group is not None and group in self.q_by_group_:
            q_hat = self.q_by_group_[group][alpha]
        else:
            q_hat = self.q_global_[alpha]
        half_w = q_hat * np.maximum(np.asarray(sigma, dtype=float), self.min_sigma)
        lo = np.asarray(yhat, dtype=float) - half_w
        hi = np.asarray(yhat, dtype=float) + half_w
        if clip_zero:
            lo = np.clip(lo, 0.0, None)
        return lo, hi


class ConformalizedQuantileRegression:
    """CQR (Romano et al. 2019): nonconformity score = max(q_lo - y, y - q_hi)."""

    def __init__(self, alphas: Tuple[float, ...] = (0.20, 0.05)):
        self.alphas = alphas
        self.adj_global_: Dict[float, float] = {}
        self.adj_by_group_: Dict[str, Dict[float, float]] = {}

    def fit(
        self,
        y_cal: np.ndarray,
        q_lo_cal: Dict[float, np.ndarray],
        q_hi_cal: Dict[float, np.ndarray],
        groups: np.ndarray | None = None,
    ) -> "ConformalizedQuantileRegression":
        yt = np.asarray(y_cal, dtype=float)
        for alpha in self.alphas:
            scores = np.maximum(q_lo_cal[alpha] - yt, yt - q_hi_cal[alpha])
            self.adj_global_[alpha] = conformal_quantile(scores, alpha)
            if groups is not None:
                for g in np.unique(groups):
                    mask = groups == g
                    sg = str(g)
                    self.adj_by_group_.setdefault(sg, {})
                    if int(mask.sum()) >= 30:
                        self.adj_by_group_[sg][alpha] = conformal_quantile(scores[mask], alpha)
                    else:
                        self.adj_by_group_[sg][alpha] = self.adj_global_[alpha]
        return self

    def predict_interval(
        self,
        q_lo: np.ndarray,
        q_hi: np.ndarray,
        alpha: float = 0.20,
        group: str | None = None,
        clip_zero: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray]:
        if group is not None and group in self.adj_by_group_:
            adj = self.adj_by_group_[group][alpha]
        else:
            adj = self.adj_global_[alpha]
        lo = np.asarray(q_lo, dtype=float) - adj
        hi = np.asarray(q_hi, dtype=float) + adj
        if clip_zero:
            lo = np.clip(lo, 0.0, None)
            hi = np.maximum(hi, lo)
        return lo, hi
