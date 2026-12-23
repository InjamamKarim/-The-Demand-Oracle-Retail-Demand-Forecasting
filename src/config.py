"""Central configuration loader and shared paths/palette constants."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List

import yaml

ROOT_DIR = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT_DIR / "configs" / "config.yaml"
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
DATA_DIR = ARTIFACTS_DIR / "data"
TABLES_DIR = ARTIFACTS_DIR / "tables"
REPORTS_DIR = ROOT_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
DASHBOARD_DIR = ROOT_DIR / "dashboard"
DOCS_DIR = ROOT_DIR / "docs"
NOTEBOOKS_DIR = ROOT_DIR / "notebooks"

# Cohesive publication palette (FT / Economist inspired)
PALETTE = {
    "ink": "#1B2A41",          # primary text, actuals
    "oracle": "#0F766E",       # reconciled oracle / primary model
    "oracle_light": "#14B8A6", # secondary teal highlight
    "baseline": "#C2410C",     # legacy / seasonal naive / drift alert
    "amber": "#B45309",        # warning / promo markers
    "slate": "#64748B",        # neutral / secondary series
    "slate_light": "#CBD5E1",  # borders / gridlines
    "indigo": "#3730A3",       # ML challenger / comparison accent
    "plum": "#7E22CE",         # state-space / theory accent
    "bg": "#FCFCFB",           # warm clean canvas
    "panel_bg": "#F4F6F8",     # subtle panel tint
    "grid": "#E5E7EB",
    "good_bg": "#ECFDF5",
    "bad_bg": "#FFF7ED",
}


def ensure_dirs() -> None:
    """Ensure all output directories exist."""
    for d in (ARTIFACTS_DIR, DATA_DIR, TABLES_DIR, REPORTS_DIR, FIGURES_DIR, DASHBOARD_DIR, DOCS_DIR, NOTEBOOKS_DIR):
        d.mkdir(parents=True, exist_ok=True)


def load_config(path: Path | None = None) -> Dict[str, Any]:
    """Load YAML configuration."""
    cfg_path = path or CONFIG_PATH
    with cfg_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def set_plot_style() -> None:
    """Apply consistent publication-grade matplotlib styling."""
    import matplotlib as mpl

    mpl.rcParams.update({
        "figure.facecolor": PALETTE["bg"],
        "axes.facecolor": PALETTE["bg"],
        "savefig.facecolor": PALETTE["bg"],
        "axes.edgecolor": PALETTE["slate_light"],
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": PALETTE["grid"],
        "grid.linewidth": 0.6,
        "grid.alpha": 0.85,
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.titlecolor": PALETTE["ink"],
        "axes.labelsize": 9.5,
        "axes.labelcolor": PALETTE["ink"],
        "xtick.color": PALETTE["slate"],
        "ytick.color": PALETTE["slate"],
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.frameon": True,
        "legend.facecolor": "#FFFFFF",
        "legend.edgecolor": PALETTE["grid"],
        "legend.fontsize": 8.3,
        "figure.titlesize": 13.5,
        "figure.titleweight": "bold",
    })


@dataclass(frozen=True)
class HierarchySpec:
    """Canonical hierarchy specification linking bottom nodes to all aggregated levels."""

    all_ids: List[str]
    bottom_ids: List[str]
    levels: Dict[str, List[str]]
    node_to_level: Dict[str, str]
    S: Any  # np.ndarray of shape (n_all, n_bottom)
