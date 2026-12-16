"""Shared non-parametric statistical helpers for OpenDev Nov 2026 study.

Centralizes Mann-Whitney U / Cliff's delta, Romano (2006) effect-size thresholds,
Spearman magnitude labels, p-value formatting, and step-down Holm-Bonferroni
family-wise error rate (FWER) correction so src/analyze.py and src/visualize.py
share a single audited implementation.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu


def cliffs_delta_magnitude(delta: float, lowercase: bool = False) -> str:
    """Classify |Cliff's delta| using Romano et al. (2006) thresholds."""
    ad = abs(delta)
    if ad < 0.147:
        mag = "Negligible"
    elif ad < 0.33:
        mag = "Small"
    elif ad < 0.474:
        mag = "Medium"
    else:
        mag = "Large"
    return mag.lower() if lowercase else mag


def cliffs_delta_full(
    x: pd.Series | np.ndarray,
    y: pd.Series | np.ndarray,
) -> tuple[float, str, float, float]:
    """Compute exact rank-based Cliff's delta, Romano (2006) magnitude, MWU U, and two-sided p-value."""
    x_arr = np.asarray(x, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    x_arr = x_arr[~np.isnan(x_arr)]
    y_arr = y_arr[~np.isnan(y_arr)]
    if len(x_arr) == 0 or len(y_arr) == 0:
        raise ValueError("cliffs_delta: both input groups must be non-empty after removing NaNs.")

    u_stat, p_val = mannwhitneyu(x_arr, y_arr, alternative="two-sided")
    delta = (2.0 * u_stat) / (len(x_arr) * len(y_arr)) - 1.0
    mag = cliffs_delta_magnitude(delta, lowercase=False)
    return float(delta), mag, float(u_stat), float(p_val)


def format_p_value(p_val: float | None, with_prefix: bool = False, sci_digits: int = 2) -> str:
    """Format a p-value safely across extreme small values and NaNs."""
    if p_val is None or np.isnan(p_val):
        return "p = n/a" if with_prefix else "n/a"
    if p_val < 1e-300:
        return "p < 1e-300" if with_prefix else "< 1e-300"
    if with_prefix:
        return f"p = {p_val:.{sci_digits}e}"
    if p_val < 0.001:
        return f"{p_val:.{sci_digits}e}"
    return f"{p_val:.4f}"


def rho_magnitude(rho: float) -> str:
    """Classify |Spearman's rho| into standard qualitative strength bands."""
    ar = abs(rho)
    if ar < 0.10:
        return "Negligible"
    if ar < 0.30:
        return "Small"
    if ar < 0.50:
        return "Moderate"
    return "Strong"


def holm_bonferroni(p_values: list[float]) -> list[float]:
    """Compute step-down Holm-Bonferroni adjusted p-values preserving input order."""
    m = len(p_values)
    if m == 0:
        return []
    p_arr = np.asarray(p_values, dtype=float)
    if np.any(np.isnan(p_arr)):
        raise ValueError("holm_bonferroni: input p_values must not contain NaN.")
    indexed = sorted(enumerate(p_arr.tolist()), key=lambda kv: kv[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p_val) in enumerate(indexed):
        adj = min(1.0, float(p_val) * (m - rank))
        running_max = max(running_max, adj)
        adjusted[orig_idx] = running_max
    return adjusted
