"""04 Intermittent Demand models: Croston (1972), SBA (Syntetos-Boylan 2005), and TSB (Teunter-Syntetos-Babai 2011)."""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np

from src.models import ForecastResult


def _simulate_intermittent_quantiles(
    p_arrive: float,
    mean_size: float,
    h: int,
    size_var: float,
    is_closed_future: np.ndarray | None = None,
    n_sims: int = 1200,
    seed: int = 42,
) -> Tuple[np.ndarray, Dict[float, np.ndarray]]:  # type: ignore[name-defined]
    """Compound Bernoulli × shifted NegBin predictive distribution for intermittent SKUs."""
    rng = np.random.default_rng(seed)
    p = float(np.clip(p_arrive, 0.001, 0.999))
    m_pos = max(mean_size - 1.0, 0.05)
    var_pos = max(size_var, m_pos * 1.05)
    # Fit Negative Binomial on (size - 1) via method of moments
    if var_pos > m_pos:
        r = max(m_pos ** 2 / (var_pos - m_pos), 0.4)
        prob_nb = r / (r + m_pos)
        sizes = 1.0 + rng.negative_binomial(r, prob_nb, size=(n_sims, h))
    else:
        sizes = 1.0 + rng.poisson(m_pos, size=(n_sims, h))
    arrivals = rng.binomial(1, p, size=(n_sims, h))
    samples = arrivals * sizes
    if is_closed_future is not None:
        samples[:, is_closed_future == 1] = 0.0

    std = np.std(samples, axis=0)
    qs = {q: np.quantile(samples, q, axis=0) for q in (0.025, 0.10, 0.50, 0.90, 0.975)}
    return std, qs


def _croston_core(y: np.ndarray, alpha: float = 0.10, sba: bool = False) -> Tuple[float, float, float, np.ndarray]:  # type: ignore[name-defined]
    """Run causal Croston / SBA smoothing and return (forecast_rate, z_hat, p_hat, fitted)."""
    y = np.asarray(y, dtype=float)
    nz = np.where(y > 0)[0]
    if len(nz) == 0:
        return 0.0, 0.0, 0.0, np.zeros_like(y)

    z = float(y[nz[0]])
    p = float(nz[0] + 1)
    q = 1.0
    factor = (1.0 - alpha / 2.0) if sba else 1.0
    fitted = np.zeros_like(y)

    for t in range(len(y)):
        fitted[t] = factor * z / max(p, 1.0)
        if y[t] > 0:
            z = alpha * y[t] + (1.0 - alpha) * z
            p = alpha * q + (1.0 - alpha) * p
            q = 1.0
        else:
            q += 1.0

    fc_rate = factor * z / max(p, 1.0)
    p_arrive = np.clip(1.0 / max(p, 1.0), 0.001, 0.999)
    return float(fc_rate), float(z), float(p_arrive), fitted


def _tsb_core(y: np.ndarray, alpha_z: float = 0.10, alpha_p: float = 0.08) -> Tuple[float, float, float, np.ndarray]:  # type: ignore[name-defined]
    """Teunter-Syntetos-Babai (TSB): updates arrival probability every period (handles obsolescence!)."""
    y = np.asarray(y, dtype=float)
    nz = np.where(y > 0)[0]
    if len(nz) == 0:
        return 0.0, 0.0, 0.0, np.zeros_like(y)

    z = float(np.mean(y[nz[: min(3, len(nz))]]))
    p = float(np.mean(y[: min(28, len(y))] > 0))
    p = max(p, 0.01)
    fitted = np.zeros_like(y)

    for t in range(len(y)):
        fitted[t] = p * z
        if y[t] > 0:
            z = alpha_z * y[t] + (1.0 - alpha_z) * z
            p = alpha_p * 1.0 + (1.0 - alpha_p) * p
        else:
            p = (1.0 - alpha_p) * p
    return float(p * z), float(z), float(np.clip(p, 0.001, 0.999)), fitted


def fit_predict_intermittent(
    y_train: np.ndarray,
    method: str = "SBA",
    h: int = 28,
    alpha: float = 0.10,
    is_closed_future: np.ndarray | None = None,
    seed: int = 42,
) -> ForecastResult:
    """Fit Croston, SBA, or TSB and return compound probabilistic forecast."""
    y = np.asarray(y_train, dtype=float)
    if method == "Croston":
        fc_rate, z_hat, p_hat, fitted = _croston_core(y, alpha=alpha, sba=False)
    elif method == "SBA":
        fc_rate, z_hat, p_hat, fitted = _croston_core(y, alpha=alpha, sba=True)
    elif method == "TSB":
        fc_rate, z_hat, p_hat, fitted = _tsb_core(y, alpha_z=alpha, alpha_p=0.06)
    else:
        raise ValueError(f"Unknown intermittent method: {method}")

    mean = np.full(h, max(fc_rate, 0.0), dtype=float)
    if is_closed_future is not None:
        mean = np.where(is_closed_future == 1, 0.0, mean)

    nz_vals = y[y > 0]
    size_var = float(np.var(nz_vals, ddof=1)) if len(nz_vals) > 2 else max(z_hat, 1.0)
    std, qs = _simulate_intermittent_quantiles(
        p_arrive=p_hat,
        mean_size=max(z_hat, 1.0),
        h=h,
        size_var=size_var,
        is_closed_future=is_closed_future,
        seed=seed,
    )
    resid = y[1:] - fitted[1:]
    return ForecastResult(
        model_name=method,
        mean=mean,
        std=std,
        quantiles=qs,
        fitted=fitted,
        residuals=resid,
        extra={"p_arrive_hat": round(p_hat, 4), "size_hat": round(z_hat, 4)},
    )
