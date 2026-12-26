"""Statistical validation, assumption checking, and accuracy guardrails."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats


def safe_float(value: Any, decimals: int = 6) -> float | None:
    """Convert numpy/pandas scalars to JSON-safe Python floats."""
    if value is None:
        return None
    try:
        f = float(value)
        if math.isnan(f) or math.isinf(f):
            return None
        return round(f, decimals)
    except (TypeError, ValueError):
        return None


def fmt_num(value: Any, decimals: int = 4) -> str:
    val = safe_float(value, decimals=decimals)
    if val is None:
        return "N/A"
    if abs(val) >= 1000:
        return f"{val:,.{min(decimals, 2)}f}"
    if abs(val) < 0.0001 and val != 0:
        return f"{val:.3e}"
    return f"{val:,.{decimals}f}".rstrip("0").rstrip(".") if decimals > 2 else f"{val:,.{decimals}f}"


def fmt_pct(prob: Any, decimals: int = 2) -> str:
    val = safe_float(prob, decimals=6)
    if val is None:
        return "N/A"
    return f"{val * 100:.{decimals}f}%"


def check_normality(series: pd.Series, label: str = "sample") -> dict[str, Any]:
    """Run Shapiro-Wilk (n<=5000) or D'Agostino-Pearson test for normality."""
    clean = pd.to_numeric(series, errors="coerce").dropna()
    n = len(clean)
    if n < 8:
        return {
            "check": f"Normality ({label})",
            "test": "Sample too small",
            "statistic": None,
            "p_value": None,
            "passed": None,
            "note": f"n={n} < 8; formal normality test unreliable. Interpret parametric tests cautiously.",
        }
    if clean.nunique() <= 1:
        return {
            "check": f"Normality ({label})",
            "test": "Constant values",
            "statistic": None,
            "p_value": None,
            "passed": False,
            "note": f"{label} has zero variance (all values identical).",
        }

    try:
        if n <= 5000:
            stat, p_val = stats.shapiro(clean)
            test_name = "Shapiro-Wilk"
        else:
            sample = clean.sample(5000, random_state=42)
            stat, p_val = stats.normaltest(sample)
            test_name = "D'Agostino-Pearson (n=5000 sample)"
        passed = bool(p_val >= 0.05)
        note = (
            f"Consistent with normality (p={p_val:.4f} >= 0.05)."
            if passed
            else f"Deviates from normality (p={p_val:.4f} < 0.05); "
            + ("CLT typically protects inference at n>=30." if n >= 30 else "Consider non-parametric test.")
        )
        return {
            "check": f"Normality ({label})",
            "test": test_name,
            "statistic": safe_float(stat, 4),
            "p_value": safe_float(p_val, 6),
            "passed": passed,
            "note": note,
        }
    except Exception as exc:
        return {
            "check": f"Normality ({label})",
            "test": "Skipped",
            "statistic": None,
            "p_value": None,
            "passed": None,
            "note": f"Could not evaluate normality: {exc}",
        }


def check_equal_variance(group_a: pd.Series, group_b: pd.Series, labels: tuple[str, str]) -> dict[str, Any]:
    """Run Levene's test for homogeneity of variances."""
    a = pd.to_numeric(group_a, errors="coerce").dropna()
    b = pd.to_numeric(group_b, errors="coerce").dropna()
    if len(a) < 3 or len(b) < 3:
        return {
            "check": "Equal Variance (Levene)",
            "test": "Levene",
            "statistic": None,
            "p_value": None,
            "passed": None,
            "note": "Insufficient sample size in one or both groups.",
        }
    stat, p_val = stats.levene(a, b)
    passed = bool(p_val >= 0.05)
    note = (
        f"Variances between {labels[0]} and {labels[1]} look comparable (p={p_val:.4f})."
        if passed
        else f"Unequal variances detected (p={p_val:.4f} < 0.05); Welch's adjustment is recommended."
    )
    return {
        "check": "Equal Variance (Levene)",
        "test": "Levene",
        "statistic": safe_float(stat, 4),
        "p_value": safe_float(p_val, 6),
        "passed": passed,
        "note": note,
    }


def check_chi_square_expected(expected: np.ndarray) -> dict[str, Any]:
    """Check Cochran's rule for chi-square validity."""
    flat = np.asarray(expected, dtype=float).ravel()
    total = len(flat)
    lt5 = int(np.sum(flat < 5))
    lt1 = int(np.sum(flat < 1))
    pct_lt5 = (lt5 / total * 100.0) if total else 0.0
    passed = (lt1 == 0) and (pct_lt5 <= 20.0)
    note = (
        f"All expected counts satisfy Cochran's rule (min={flat.min():.2f}, {pct_lt5:.1f}% < 5)."
        if passed
        else f"{lt5}/{total} cells ({pct_lt5:.1f}%) have expected count < 5 (min={flat.min():.2f}). "
        "Chi-square p-value may be approximate; consider Fisher's exact test or merging sparse categories."
    )
    return {
        "check": "Expected Cell Counts (Cochran's Rule)",
        "test": "Min expected >= 1 & >=80% cells >= 5",
        "statistic": safe_float(flat.min(), 2),
        "p_value": None,
        "passed": bool(passed),
        "note": note,
    }


def check_sample_size_warning(n: int, min_recommended: int = 30) -> list[str]:
    warnings: list[str] = []
    if n == 0:
        warnings.append("No valid non-missing observations were available for calculation.")
    elif n < 10:
        warnings.append(f"Very small sample size (n={n}). Results have high uncertainty and low statistical power.")
    elif n < min_recommended:
        warnings.append(
            f"Moderate/small sample size (n={n} < {min_recommended}). "
            "Check normality assumptions carefully and interpret confidence intervals broadly."
        )
    return warnings


def correlation_strength(r: float) -> str:
    ar = abs(r)
    if ar >= 0.8:
        return "very strong"
    if ar >= 0.6:
        return "strong"
    if ar >= 0.4:
        return "moderate"
    if ar >= 0.2:
        return "weak"
    return "negligible / very weak"


def churn_risk_category(prob: float) -> str:
    if prob >= 0.65:
        return "High Risk"
    if prob >= 0.35:
        return "Medium Risk"
    return "Low Risk"
