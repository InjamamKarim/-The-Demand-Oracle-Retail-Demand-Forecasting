"""Forecasting model families and shared ForecastResult container."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict

import numpy as np


@dataclass
class ForecastResult:
    """Unified predictive output for a single series over horizon h."""

    model_name: str
    mean: np.ndarray                         # shape (h,), raw sales scale (>= 0)
    std: np.ndarray                          # shape (h,), predictive std (>= 0)
    quantiles: Dict[float, np.ndarray]       # keys include 0.025, 0.10, 0.50, 0.90, 0.975
    fitted: np.ndarray = field(default_factory=lambda: np.array([]))
    residuals: np.ndarray = field(default_factory=lambda: np.array([]))
    extra: Dict[str, object] = field(default_factory=dict)


def gaussian_quantiles(mean: np.ndarray, std: np.ndarray, clip_zero: bool = True) -> Dict[float, np.ndarray]:
    """Compute standard predictive quantiles under N(mean, std^2)."""
    z_map = {
        0.025: -1.959964,
        0.10: -1.281552,
        0.50: 0.0,
        0.90: 1.281552,
        0.975: 1.959964,
    }
    out = {}
    for q, z in z_map.items():
        vals = mean + z * std
        if clip_zero:
            vals = np.clip(vals, 0.0, None)
        out[q] = vals
    return out


def lognormal_quantiles(mu_log: np.ndarray, sd_log: np.ndarray) -> Dict[float, np.ndarray]:
    """Compute exact predictive quantiles when log1p(Y) ~ N(mu_log, sd_log^2)."""
    z_map = {
        0.025: -1.959964,
        0.10: -1.281552,
        0.50: 0.0,
        0.90: 1.281552,
        0.975: 1.959964,
    }
    out = {}
    for q, z in z_map.items():
        out[q] = np.clip(np.expm1(mu_log + z * sd_log), 0.0, None)
    return out
