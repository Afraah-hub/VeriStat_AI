"""Core statistical, probability, inference, and predictive analytics engine.

Every numerical value returned by the AI Chat Assistant originates strictly
from calculations performed in this module using Pandas, NumPy, SciPy,
Statsmodels, Scikit-learn, and SHAP.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from scipy import stats

from .models import (
    AnalysisPlan,
    CalculationDetails,
    ProbabilityKind,
    ResultSummary,
    StatisticalMethodInfo,
    VisualizationPayload,
)
from .validators import (
    check_chi_square_expected,
    check_equal_variance,
    check_normality,
    check_sample_size_warning,
    churn_risk_category,
    correlation_strength,
    fmt_num,
    fmt_pct,
    safe_float,
)

warnings.filterwarnings("ignore")

# Unified clean Plotly visual theme
_COLORS = {
    "primary": "#2563eb",
    "secondary": "#0f766e",
    "accent": "#d97706",
    "danger": "#dc2626",
    "muted": "#64748b",
    "purple": "#7c3aed",
    "grid": "#e2e8f0",
    "bg": "#ffffff",
}


def _apply_layout(fig: go.Figure, title: str, x_title: str = "", y_title: str = "", height: int = 360) -> dict[str, Any]:
    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color="#0f172a"), x=0.02),
        xaxis=dict(title=x_title, gridcolor=_COLORS["grid"], zerolinecolor="#cbd5e1"),
        yaxis=dict(title=y_title, gridcolor=_COLORS["grid"], zerolinecolor="#cbd5e1"),
        plot_bgcolor=_COLORS["bg"],
        paper_bgcolor=_COLORS["bg"],
        font=dict(family="Inter, system-ui, sans-serif", size=12, color="#334155"),
        margin=dict(l=52, r=24, t=48, b=48),
        height=height,
        hovermode="closest",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig.to_plotly_json()


def _detect_id_col(df: pd.DataFrame) -> str | None:
    for col in df.columns:
        lc = col.lower()
        if any(k in lc for k in ("customer_id", "cust_id", "client_id", "user_id")):
            return col
    return None


def _match_value_mask(series: pd.Series, target_value: str) -> pd.Series:
    """Case-insensitive exact or substring match for categorical/boolean events."""
    s_str = series.astype(str).str.strip().str.lower()
    t = str(target_value).strip().lower()
    exact = s_str == t
    if exact.any():
        return exact
    # Handle boolean synonyms
    if t in ("yes", "true", "1", "discounted", "churned"):
        syn = s_str.isin(["yes", "true", "1", "1.0", "y"])
        if syn.any():
            return syn
    if t in ("no", "false", "0", "non-discounted", "retained"):
        syn = s_str.isin(["no", "false", "0", "0.0", "n"])
        if syn.any():
            return syn
    # Fallback substring match
    return s_str.str.contains(t, regex=False, na=False)


def _wilson_ci(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    z = stats.norm.ppf(1 - alpha / 2)
    p = k / n
    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    half = z * np.sqrt((p * (1 - p) + z**2 / (4 * n)) / n) / denom
    return (max(0.0, float(center - half)), min(1.0, float(center + half)))


def _cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = len(a), len(b)
    if na < 2 or nb < 2:
        return 0.0
    var_a = np.var(a, ddof=1)
    var_b = np.var(b, ddof=1)
    pooled = np.sqrt(((na - 1) * var_a + (nb - 1) * var_b) / max(na + nb - 2, 1))
    return float((np.mean(a) - np.mean(b)) / pooled) if pooled > 0 else 0.0


def _cramers_v(chi2: float, n: int, r: int, k: int) -> float:
    denom = n * max(min(r - 1, k - 1), 1)
    return float(np.sqrt(chi2 / denom)) if denom > 0 else 0.0


def _make_limitation_bundle(message: str, missing_info: list[str], total_rows: int) -> dict[str, Any]:
    return {
        "method_info": StatisticalMethodInfo(
            category="data_limitation",
            method_name="Data Sufficiency Check",
            formula="N/A — required columns or sufficient data not available",
            probability_kind="not_applicable",
            assumptions=["Calculations require observed columns present in the uploaded dataset."],
            assumption_checks=[],
        ),
        "calculation": CalculationDetails(
            sample_size=0,
            total_rows_in_dataset=total_rows,
            missing_excluded=0,
            unit_of_analysis="dataset",
            formula_substituted="Calculation halted to prevent fabricated numbers.",
            steps=missing_info,
            raw_metrics={"limitation": message},
        ),
        "result": ResultSummary(
            headline_value="Insufficient Data",
            percentage=None,
            key_metrics=[],
            decision="Cannot compute reliably",
            warnings=[message],
        ),
        "visualization": VisualizationPayload(chart_type="none", title=""),
        "facts": {"limitation_message": message, "missing_info": missing_info},
        "limitations": [message] + missing_info,
    }


def _describe_series(df: pd.DataFrame, plan: AnalysisPlan, alpha: float) -> dict[str, Any]:
    col = plan.params.get("column") or (plan.required_columns[0] if plan.required_columns else None)
    if not col or col not in df.columns:
        num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if not num_cols:
            return _make_limitation_bundle(
                "No numeric column was found for descriptive statistics.",
                ["Upload a dataset with at least one numeric measure column."],
                len(df),
            )
        col = num_cols[0]

    raw_s = df[col]
    num = pd.to_numeric(raw_s, errors="coerce")
    total_rows = len(df)
    clean = num.dropna()
    missing_excluded = int(num.isna().sum())
    n = len(clean)

    if n == 0:
        return _make_limitation_bundle(
            f"Column '{col}' contains no valid numeric observations.",
            [f"All {total_rows} values in '{col}' are missing or non-numeric."],
            total_rows,
        )

    mean_val = float(clean.mean())
    median_val = float(clean.median())
    modes = clean.mode()
    mode_val = float(modes.iloc[0]) if len(modes) else None
    var_sample = float(clean.var(ddof=1)) if n > 1 else 0.0
    var_pop = float(clean.var(ddof=0))
    std_sample = float(clean.std(ddof=1)) if n > 1 else 0.0
    min_val = float(clean.min())
    max_val = float(clean.max())
    rng_val = max_val - min_val
    q1, q2, q3 = [float(x) for x in clean.quantile([0.25, 0.50, 0.75])]
    iqr = q3 - q1
    pcts = {f"P{p}": safe_float(clean.quantile(p / 100.0), 4) for p in (5, 10, 25, 50, 75, 90, 95)}
    skew_val = safe_float(stats.skew(clean), 4) if n >= 3 else None
    kurt_val = safe_float(stats.kurtosis(clean), 4) if n >= 4 else None
    cv = (std_sample / mean_val * 100.0) if mean_val != 0 else None

    # IQR outliers
    lower_fence = q1 - 1.5 * iqr
    upper_fence = q3 + 1.5 * iqr
    outlier_count = int(((clean < lower_fence) | (clean > upper_fence)).sum())

    norm_check = check_normality(clean, label=col)
    warnings_list = check_sample_size_warning(n)
    if missing_excluded > 0:
        warnings_list.append(f"{missing_excluded} missing/non-numeric rows excluded (complete-case n={n}).")

    fig = go.Figure()
    fig.add_trace(
        go.Histogram(
            x=clean.tolist(),
            nbinsx=min(35, max(10, int(np.sqrt(n)))),
            name=col,
            marker_color=_COLORS["primary"],
            opacity=0.82,
        )
    )
    fig.add_vline(x=mean_val, line_dash="dash", line_color=_COLORS["danger"], annotation_text=f"Mean: {fmt_num(mean_val, 2)}")
    fig.add_vline(x=median_val, line_dash="dot", line_color=_COLORS["secondary"], annotation_text=f"Median: {fmt_num(median_val, 2)}")
    plotly_fig = _apply_layout(fig, f"Distribution of {col} (n={n:,})", x_title=col, y_title="Frequency")

    table_rows = [
        ["Count (n)", f"{n:,}"],
        ["Missing Excluded", f"{missing_excluded:,}"],
        ["Mean (μ̂)", fmt_num(mean_val, 4)],
        ["Median (Q2)", fmt_num(median_val, 4)],
        ["Mode", fmt_num(mode_val, 4) if mode_val is not None else "N/A"],
        ["Sample Variance (s²)", fmt_num(var_sample, 4)],
        ["Sample Std Dev (s)", fmt_num(std_sample, 4)],
        ["Coeff. of Variation", f"{cv:.2f}%" if cv is not None else "N/A"],
        ["Min / Max", f"{fmt_num(min_val, 2)} / {fmt_num(max_val, 2)}"],
        ["Range", fmt_num(rng_val, 4)],
        ["Q1 / Q3 / IQR", f"{fmt_num(q1, 2)} / {fmt_num(q3, 2)} / {fmt_num(iqr, 2)}"],
        ["P5 / P95", f"{fmt_num(pcts['P5'], 2)} / {fmt_num(pcts['P95'], 2)}"],
        ["Skewness / Excess Kurtosis", f"{skew_val} / {kurt_val}"],
        ["IQR Outliers", f"{outlier_count:,} ({outlier_count / n * 100:.1f}%)"],
    ]

    key_metrics = [
        {"label": "Mean", "value": fmt_num(mean_val, 2)},
        {"label": "Median", "value": fmt_num(median_val, 2)},
        {"label": "Std Dev (s)", "value": fmt_num(std_sample, 2)},
        {"label": "IQR", "value": fmt_num(iqr, 2)},
        {"label": "Min – Max", "value": f"{fmt_num(min_val, 2)} – {fmt_num(max_val, 2)}"},
        {"label": "Sample Size (n)", "value": f"{n:,}"},
    ]

    return {
        "method_info": StatisticalMethodInfo(
            category="descriptive_statistics",
            method_name="Comprehensive Descriptive Statistics",
            formula="x̄ = (1/n)Σxᵢ ;  s² = Σ(xᵢ - x̄)² / (n - 1) ;  IQR = Q3 - Q1",
            probability_kind="not_applicable",
            assumptions=[
                "Data values represent valid measurements on an interval or ratio scale.",
                "Missing observations are excluded listwise without imputation.",
            ],
            assumption_checks=[norm_check],
        ),
        "calculation": CalculationDetails(
            sample_size=n,
            total_rows_in_dataset=total_rows,
            missing_excluded=missing_excluded,
            unit_of_analysis="row",
            formula_substituted=f"x̄ = {clean.sum():,.2f} / {n:,} = {mean_val:,.4f} ;  s = √({var_sample:,.4f}) = {std_sample:,.4f}",
            steps=[
                f"Filtered numeric values in '{col}': {n:,} valid rows ({missing_excluded:,} missing excluded).",
                f"Computed central tendency: Mean={fmt_num(mean_val, 4)}, Median={fmt_num(median_val, 4)}, Mode={fmt_num(mode_val, 4)}.",
                f"Computed dispersion: Sample Var={fmt_num(var_sample, 4)}, Pop Var={fmt_num(var_pop, 4)}, Std Dev={fmt_num(std_sample, 4)}, Range={fmt_num(rng_val, 4)}.",
                f"Computed quartiles: Q1={fmt_num(q1, 4)}, Q2={fmt_num(q2, 4)}, Q3={fmt_num(q3, 4)}, IQR={fmt_num(iqr, 4)}.",
                f"Identified {outlier_count:,} potential outliers outside [{fmt_num(lower_fence, 2)}, {fmt_num(upper_fence, 2)}].",
            ],
            raw_metrics={
                "column": col,
                "n": n,
                "mean": safe_float(mean_val, 4),
                "median": safe_float(median_val, 4),
                "mode": safe_float(mode_val, 4),
                "variance_sample": safe_float(var_sample, 4),
                "variance_population": safe_float(var_pop, 4),
                "std_sample": safe_float(std_sample, 4),
                "min": safe_float(min_val, 4),
                "max": safe_float(max_val, 4),
                "q1": safe_float(q1, 4),
                "q3": safe_float(q3, 4),
                "iqr": safe_float(iqr, 4),
                "percentiles": pcts,
                "skewness": skew_val,
                "kurtosis": kurt_val,
                "outliers": outlier_count,
                "normality": norm_check,
            },
        ),
        "result": ResultSummary(
            headline_value=f"Mean = {fmt_num(mean_val, 2)} (Median = {fmt_num(median_val, 2)})",
            percentage=None,
            key_metrics=key_metrics,
            decision=None,
            validation_notes=[f"Skewness = {skew_val}; {'mean and median are close' if abs((mean_val - median_val) / max(std_sample, 1e-9)) < 0.2 else 'distribution is skewed — median is a robust center'}."],
            warnings=warnings_list,
        ),
        "visualization": VisualizationPayload(
            chart_type="histogram",
            title=f"Distribution of {col}",
            plotly_figure=plotly_fig,
            table={"headers": ["Statistic", "Value"], "rows": table_rows},
        ),
        "facts": {
            "kind": "descriptive_summary",
            "column": col,
            "n": n,
            "mean": safe_float(mean_val, 4),
            "median": safe_float(median_val, 4),
            "mode": safe_float(mode_val, 4),
            "std": safe_float(std_sample, 4),
            "min": safe_float(min_val, 4),
            "max": safe_float(max_val, 4),
            "iqr": safe_float(iqr, 4),
            "skewness": skew_val,
            "outliers": outlier_count,
            "normality_passed": norm_check.get("passed"),
        },
        "limitations": warnings_list,
    }


def _correlation_analysis(df: pd.DataFrame, plan: AnalysisPlan, alpha: float) -> dict[str, Any]:
    cols = [c for c in plan.required_columns if c in df.columns]
    if len(cols) < 2:
        num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if len(num_cols) < 2:
            return _make_limitation_bundle(
                "At least two numeric columns are required for correlation analysis.",
                ["Specify two numeric columns present in the dataset."],
                len(df),
            )
        cols = num_cols[:2]

    col_x, col_y = cols[0], cols[1]
    pair = pd.DataFrame(
        {
            "x": pd.to_numeric(df[col_x], errors="coerce"),
            "y": pd.to_numeric(df[col_y], errors="coerce"),
        }
    )
    total_rows = len(df)
    clean = pair.dropna()
    missing_excluded = total_rows - len(clean)
    n = len(clean)

    if n < 3:
        return _make_limitation_bundle(
            f"Insufficient complete pairs (n={n}) between '{col_x}' and '{col_y}'.",
            ["Correlation requires at least 3 paired numeric observations."],
            total_rows,
        )

    x = clean["x"].to_numpy()
    y = clean["y"].to_numpy()
    r_pearson, p_pearson = stats.pearsonr(x, y)
    r_spearman, p_spearman = stats.spearmanr(x, y)
    cov_val = float(np.cov(x, y, ddof=1)[0, 1])

    # Fisher z CI for Pearson r
    if n > 3 and abs(r_pearson) < 0.999999:
        z_r = np.arctanh(r_pearson)
        se_z = 1.0 / np.sqrt(n - 3)
        z_crit = stats.norm.ppf(1 - alpha / 2)
        ci_low, ci_high = float(np.tanh(z_r - z_crit * se_z)), float(np.tanh(z_r + z_crit * se_z))
    else:
        ci_low, ci_high = safe_float(r_pearson), safe_float(r_pearson)

    # Check normality to recommend Pearson vs Spearman
    nx = check_normality(clean["x"], label=col_x)
    ny = check_normality(clean["y"], label=col_y)
    preferred = "pearson" if (nx.get("passed") is not False and ny.get("passed") is not False) else "spearman"
    requested = str(plan.params.get("method", "")).lower()
    if requested in ("pearson", "spearman"):
        primary_method = requested
    else:
        primary_method = "pearson"  # Show Pearson as headline, highlight Spearman alongside

    primary_r = float(r_pearson if primary_method == "pearson" else r_spearman)
    primary_p = float(p_pearson if primary_method == "pearson" else p_spearman)
    direction = "positive" if primary_r > 0.05 else ("negative" if primary_r < -0.05 else "near-zero")
    strength = correlation_strength(primary_r)
    significant = primary_p < alpha

    # OLS trendline for visual clarity
    slope, intercept = np.polyfit(x, y, 1)
    x_line = np.linspace(float(x.min()), float(x.max()), 50)
    y_line = slope * x_line + intercept

    # Downsample scatter plot cleanly if > 1500 points for snappy browser rendering
    if n > 1500:
        sample_idx = np.random.default_rng(42).choice(n, size=1500, replace=False)
        px, py = x[sample_idx], y[sample_idx]
        sample_note = f" (displaying 1,500 random points of n={n:,})"
    else:
        px, py = x, y
        sample_note = ""

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=px.tolist(),
            y=py.tolist(),
            mode="markers",
            name="Observations",
            marker=dict(color=_COLORS["primary"], size=6, opacity=0.45),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x_line.tolist(),
            y=y_line.tolist(),
            mode="lines",
            name=f"Linear Trend (slope={slope:.2f})",
            line=dict(color=_COLORS["danger"], width=2.5),
        )
    )
    plotly_fig = _apply_layout(
        fig,
        f"{col_x} vs {col_y} — r = {r_pearson:.3f}, ρ = {r_spearman:.3f}{sample_note}",
        x_title=col_x,
        y_title=col_y,
    )

    warnings_list = check_sample_size_warning(n)
    warnings_list.append("Correlation does NOT imply causation. Confounding variables may explain the observed association.")
    if missing_excluded > 0:
        warnings_list.append(f"{missing_excluded} rows with missing values in '{col_x}' or '{col_y}' were excluded.")
    if preferred == "spearman":
        warnings_list.append("One or both variables deviate from normality; Spearman rank correlation (ρ) is provided as a robust check.")

    return {
        "method_info": StatisticalMethodInfo(
            category="descriptive_statistics",
            method_name=f"{primary_method.title()} Correlation Analysis (+ Covariance & Rank Check)",
            formula="r = Σ(xᵢ - x̄)(yᵢ - ȳ) / √[Σ(xᵢ - x̄)² · Σ(yᵢ - ȳ)²] ;  Cov(X,Y) = Σ(xᵢ - x̄)(yᵢ - ȳ)/(n-1)",
            probability_kind="not_applicable",
            assumptions=[
                "Paired observations are independent.",
                "Pearson measures linear association (sensitive to outliers & non-normality).",
                "Spearman (ρ) measures monotonic association using ranks.",
                "Association does not establish cause-and-effect.",
            ],
            assumption_checks=[nx, ny],
        ),
        "calculation": CalculationDetails(
            sample_size=n,
            total_rows_in_dataset=total_rows,
            missing_excluded=missing_excluded,
            unit_of_analysis="paired row",
            formula_substituted=(
                f"Cov({col_x}, {col_y}) = {cov_val:,.4f} ;  "
                f"Pearson r = {cov_val:,.4f} / ({np.std(x, ddof=1):,.4f} × {np.std(y, ddof=1):,.4f}) = {r_pearson:.4f} ;  "
                f"Spearman ρ = {r_spearman:.4f}"
            ),
            steps=[
                f"Paired complete cases for '{col_x}' and '{col_y}': n={n:,} ({missing_excluded:,} excluded).",
                f"Computed sample covariance: Cov = {cov_val:,.4f}.",
                f"Pearson r = {r_pearson:.4f} (p = {p_pearson:.4e}), {int((1-alpha)*100)}% CI = [{ci_low:.4f}, {ci_high:.4f}].",
                f"Spearman ρ = {r_spearman:.4f} (p = {p_spearman:.4e}) for monotonic robustness.",
                f"Linear trendline: {col_y} ≈ {intercept:.2f} + ({slope:.2f}) × {col_x} (R² = {r_pearson**2:.4f}).",
            ],
            raw_metrics={
                "col_x": col_x,
                "col_y": col_y,
                "n": n,
                "pearson_r": safe_float(r_pearson, 4),
                "pearson_p": safe_float(p_pearson, 8),
                "spearman_rho": safe_float(r_spearman, 4),
                "spearman_p": safe_float(p_spearman, 8),
                "covariance": safe_float(cov_val, 4),
                "r_squared": safe_float(r_pearson**2, 4),
                "ci_low": safe_float(ci_low, 4),
                "ci_high": safe_float(ci_high, 4),
                "slope": safe_float(slope, 4),
                "intercept": safe_float(intercept, 4),
                "strength": strength,
                "direction": direction,
                "significant": significant,
            },
        ),
        "result": ResultSummary(
            headline_value=f"r = {primary_r:.4f} ({strength} {direction})",
            percentage=f"{r_pearson**2 * 100:.1f}% variance shared (R²)",
            key_metrics=[
                {"label": "Pearson r", "value": f"{r_pearson:.4f}"},
                {"label": "Spearman ρ", "value": f"{r_spearman:.4f}"},
                {"label": "P-value", "value": "< 0.0001" if primary_p < 0.0001 else f"{primary_p:.4f}"},
                {"label": "Covariance", "value": fmt_num(cov_val, 2)},
                {"label": "95% CI (r)", "value": f"[{ci_low:.3f}, {ci_high:.3f}]"},
                {"label": "Sample Size (n)", "value": f"{n:,}"},
            ],
            decision=(
                f"Statistically significant {strength} {direction} correlation (p < {alpha})"
                if significant
                else f"No statistically significant linear relationship at α={alpha}"
            ),
            validation_notes=[f"Recommended primary metric based on normality check: {preferred.title()}."],
            warnings=warnings_list,
        ),
        "visualization": VisualizationPayload(
            chart_type="scatter",
            title=f"Scatter Plot: {col_x} vs {col_y}",
            plotly_figure=plotly_fig,
            table={
                "headers": ["Metric", "Value", "P-value"],
                "rows": [
                    ["Pearson r", f"{r_pearson:.4f}", f"{p_pearson:.4e}"],
                    ["Spearman ρ", f"{r_spearman:.4f}", f"{p_spearman:.4e}"],
                    ["R² (Linear)", f"{r_pearson**2:.4f}", "—"],
                    ["Covariance", fmt_num(cov_val, 4), "—"],
                    ["Linear Slope", fmt_num(slope, 4), "—"],
                ],
            },
        ),
        "facts": {
            "kind": "correlation",
            "col_x": col_x,
            "col_y": col_y,
            "n": n,
            "pearson_r": safe_float(r_pearson, 4),
            "pearson_p": safe_float(p_pearson, 8),
            "spearman_rho": safe_float(r_spearman, 4),
            "r_squared": safe_float(r_pearson**2, 4),
            "covariance": safe_float(cov_val, 4),
            "strength": strength,
            "direction": direction,
            "significant": significant,
            "alpha": alpha,
            "slope": safe_float(slope, 4),
        },
        "limitations": warnings_list,
    }


def _correlation_matrix(df: pd.DataFrame, plan: AnalysisPlan, alpha: float) -> dict[str, Any]:
    num_df = df.select_dtypes(include=[np.number]).copy()
    # Drop pure constant columns
    num_df = num_df.loc[:, num_df.nunique(dropna=True) > 1]
    if num_df.shape[1] < 2:
        return _make_limitation_bundle(
            "Need at least two non-constant numeric columns to build a correlation matrix.",
            ["Upload a dataset with multiple numeric columns."],
            len(df),
        )
    corr = num_df.corr(method="pearson").round(3)
    cols = corr.columns.tolist()

    # Find strongest off-diagonal pair
    best_pair = None
    best_abs = -1.0
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            val = abs(corr.iloc[i, j])
            if np.isfinite(val) and val > best_abs:
                best_abs = val
                best_pair = (cols[i], cols[j], float(corr.iloc[i, j]))

    fig = go.Figure(
        data=go.Heatmap(
            z=corr.values.tolist(),
            x=cols,
            y=cols,
            zmin=-1,
            zmax=1,
            colorscale="RdBu_r",
            text=corr.values.tolist(),
            texttemplate="%{text:.2f}",
            colorbar=dict(title="r"),
        )
    )
    plotly_fig = _apply_layout(fig, "Pearson Correlation Matrix", height=420)

    return {
        "method_info": StatisticalMethodInfo(
            category="descriptive_statistics",
            method_name="Pearson Correlation Matrix",
            formula="rᵢⱼ = Cov(Xᵢ, Xⱼ) / (sᵢ · sⱼ)",
            probability_kind="not_applicable",
            assumptions=["Pairwise complete observations used per cell.", "Correlation does not imply causation."],
            assumption_checks=[],
        ),
        "calculation": CalculationDetails(
            sample_size=len(num_df),
            total_rows_in_dataset=len(df),
            missing_excluded=0,
            unit_of_analysis="pairwise rows",
            formula_substituted=f"Computed {len(cols)}×{len(cols)} Pearson correlation matrix across numeric columns.",
            steps=[
                f"Selected {len(cols)} non-constant numeric columns.",
                f"Strongest pair: {best_pair[0]} & {best_pair[1]} (r = {best_pair[2]:.3f})." if best_pair else "No valid pair found.",
            ],
            raw_metrics={"matrix": corr.to_dict(), "strongest_pair": best_pair},
        ),
        "result": ResultSummary(
            headline_value=f"Strongest: {best_pair[0]} vs {best_pair[1]} (r = {best_pair[2]:.3f})" if best_pair else "Correlation Matrix",
            key_metrics=[
                {"label": "Variables", "value": str(len(cols))},
                {"label": "Strongest |r|", "value": f"{best_abs:.3f}" if best_pair else "N/A"},
                {"label": "Dataset Rows", "value": f"{len(df):,}"},
            ],
            warnings=["Correlation does not imply causation."],
        ),
        "visualization": VisualizationPayload(
            chart_type="heatmap",
            title="Correlation Matrix Heatmap",
            plotly_figure=plotly_fig,
            table={"headers": ["Variable"] + cols, "rows": [[c] + [f"{v:.3f}" for v in corr.loc[c].tolist()] for c in cols]},
        ),
        "facts": {"kind": "correlation_matrix", "columns": cols, "strongest_pair": best_pair, "n": len(df)},
        "limitations": ["Pairwise complete cases used; sample size can vary slightly by pair if columns have missing values."],
    }


def _basic_probability(df: pd.DataFrame, plan: AnalysisPlan, alpha: float) -> dict[str, Any]:
    event_col = plan.params.get("event_col")
    event_val = plan.params.get("event_val")
    if not event_col or event_col not in df.columns:
        return _make_limitation_bundle(
            "Could not identify the target event column for probability calculation.",
            [f"Available columns: {', '.join(df.columns.tolist())}"],
            len(df),
        )

    total_rows = len(df)
    valid_df = df.dropna(subset=[event_col]).copy()
    missing_excluded = total_rows - len(valid_df)

    if event_val is None:
        # Use mode as default event if unspecified
        event_val = str(valid_df[event_col].value_counts().index[0])

    # Use unique customers when a customer ID column exists
    id_col = _detect_id_col(valid_df)
    event_mask = _match_value_mask(valid_df[event_col], str(event_val))

    if id_col:
        unit = f"unique {id_col}"
        total_n = int(valid_df[id_col].nunique())
        event_n = int(valid_df.loc[event_mask, id_col].nunique())
    else:
        unit = "record/row"
        total_n = int(len(valid_df))
        event_n = int(event_mask.sum())

    if total_n == 0:
        return _make_limitation_bundle(
            f"No valid observations in column '{event_col}'.",
            ["Check for missing data in the selected column."],
            total_rows,
        )

    prob = event_n / total_n
    comp_prob = 1.0 - prob
    ci_low, ci_high = _wilson_ci(event_n, total_n, alpha)

    # Full category breakdown for chart & table
    if id_col:
        breakdown = valid_df.groupby(event_col)[id_col].nunique().sort_values(ascending=False)
    else:
        breakdown = valid_df[event_col].value_counts()

    labels = [str(k) for k in breakdown.index[:10]]
    counts = [int(v) for v in breakdown.values[:10]]
    probs = [c / total_n * 100.0 for c in counts]
    bar_colors = [_COLORS["primary"] if str(event_val).lower() in lbl.lower() else "#cbd5e1" for lbl in labels]

    fig = go.Figure(
        go.Bar(
            x=labels,
            y=probs,
            text=[f"{p:.1f}%<br>(n={c:,})" for p, c in zip(probs, counts)],
            textposition="auto",
            marker_color=bar_colors,
        )
    )
    plotly_fig = _apply_layout(
        fig,
        f"Empirical Probability Distribution — {event_col} (N={total_n:,})",
        x_title=event_col,
        y_title="Probability (%)",
    )

    warnings_list = check_sample_size_warning(total_n)
    if missing_excluded > 0:
        warnings_list.append(f"{missing_excluded} rows with missing '{event_col}' were excluded from calculation.")

    return {
        "method_info": StatisticalMethodInfo(
            category="probability_analysis",
            method_name="Basic (Empirical) Probability",
            formula=f"P({event_val}) = Number of {unit}s with {event_col} = '{event_val}' / Total {unit}s",
            probability_kind="empirical_actual",
            assumptions=[
                "Observed historical data is representative of the target population.",
                "Each unit in the denominator is counted once without missing labels.",
                "This is an ACTUAL empirical probability calculated directly from the dataset (not an ML prediction).",
            ],
            assumption_checks=[],
        ),
        "calculation": CalculationDetails(
            sample_size=total_n,
            total_rows_in_dataset=total_rows,
            missing_excluded=missing_excluded,
            unit_of_analysis=unit,
            formula_substituted=f"P({event_val}) = {event_n:,} / {total_n:,} = {prob:.6f} ({prob * 100:.2f}%)",
            steps=[
                f"Identified total {unit}s with valid '{event_col}': N = {total_n:,}.",
                f"Counted {unit}s matching {event_col} = '{event_val}': n({event_val}) = {event_n:,}.",
                f"Computed P({event_val}) = {event_n:,} / {total_n:,} = {prob:.4f} ({prob * 100:.2f}%).",
                f"Complement probability P(Not {event_val}) = 1 - {prob:.4f} = {comp_prob:.4f} ({comp_prob * 100:.2f}%).",
                f"Computed 95% Wilson confidence interval: [{ci_low * 100:.2f}%, {ci_high * 100:.2f}%].",
            ],
            raw_metrics={
                "event_col": event_col,
                "event_val": str(event_val),
                "event_count": event_n,
                "total_count": total_n,
                "probability": safe_float(prob, 6),
                "complement": safe_float(comp_prob, 6),
                "ci_low": safe_float(ci_low, 6),
                "ci_high": safe_float(ci_high, 6),
                "unit": unit,
            },
        ),
        "result": ResultSummary(
            headline_value=f"P({event_val}) = {prob:.4f}",
            percentage=fmt_pct(prob),
            key_metrics=[
                {"label": f"Total ({unit})", "value": f"{total_n:,}"},
                {"label": f"Matching '{event_val}'", "value": f"{event_n:,}"},
                {"label": "Probability", "value": fmt_pct(prob)},
                {"label": "Complement", "value": fmt_pct(comp_prob)},
                {"label": "95% Wilson CI", "value": f"[{ci_low*100:.1f}%, {ci_high*100:.1f}%]"},
                {"label": "Type", "value": "Actual Empirical"},
            ],
            warnings=warnings_list,
        ),
        "visualization": VisualizationPayload(
            chart_type="bar",
            title=f"Probability Breakdown by {event_col}",
            plotly_figure=plotly_fig,
            table={
                "headers": [event_col, f"Count ({unit})", "Probability (%)"],
                "rows": [[l, f"{c:,}", f"{p:.2f}%"] for l, c, p in zip(labels, counts, probs)],
            },
        ),
        "facts": {
            "kind": "basic_probability",
            "event_col": event_col,
            "event_val": str(event_val),
            "event_count": event_n,
            "total_count": total_n,
            "probability": safe_float(prob, 6),
            "percentage": fmt_pct(prob),
            "ci_low": fmt_pct(ci_low),
            "ci_high": fmt_pct(ci_high),
            "unit": unit,
        },
        "limitations": warnings_list,
    }


def _conditional_probability(df: pd.DataFrame, plan: AnalysisPlan, alpha: float) -> dict[str, Any]:
    event_col = plan.params.get("event_col")
    event_val = plan.params.get("event_val")
    cond_col = plan.params.get("cond_col")
    cond_val = plan.params.get("cond_val")

    if not all([event_col, event_val, cond_col, cond_val]) or event_col not in df.columns or cond_col not in df.columns:
        return _make_limitation_bundle(
            "Could not resolve both event (A) and condition (B) columns/values from the dataset.",
            [
                f"Resolved: A=({event_col}={event_val}), B=({cond_col}={cond_val}).",
                f"Available columns: {', '.join(df.columns.tolist())}",
            ],
            len(df),
        )

    total_rows = len(df)
    valid_df = df.dropna(subset=[event_col, cond_col]).copy()
    missing_excluded = total_rows - len(valid_df)
    id_col = _detect_id_col(valid_df)

    mask_a = _match_value_mask(valid_df[event_col], str(event_val))
    mask_b = _match_value_mask(valid_df[cond_col], str(cond_val))
    mask_ab = mask_a & mask_b
    mask_not_b = ~mask_b
    mask_a_not_b = mask_a & mask_not_b

    if id_col:
        unit = f"unique {id_col}"
        n_total = int(valid_df[id_col].nunique())
        n_a = int(valid_df.loc[mask_a, id_col].nunique())
        n_b = int(valid_df.loc[mask_b, id_col].nunique())
        n_ab = int(valid_df.loc[mask_ab, id_col].nunique())
        n_not_b = int(valid_df.loc[mask_not_b, id_col].nunique())
        n_a_not_b = int(valid_df.loc[mask_a_not_b, id_col].nunique())
    else:
        unit = "row"
        n_total = int(len(valid_df))
        n_a = int(mask_a.sum())
        n_b = int(mask_b.sum())
        n_ab = int(mask_ab.sum())
        n_not_b = int(mask_not_b.sum())
        n_a_not_b = int(mask_a_not_b.sum())

    if n_total == 0 or n_b == 0:
        return _make_limitation_bundle(
            f"No observations matched the condition {cond_col} = '{cond_val}'.",
            [f"Available sample values in '{cond_col}': {', '.join(valid_df[cond_col].astype(str).unique()[:8].tolist())}"],
            total_rows,
        )

    p_a = n_a / n_total
    p_b = n_b / n_total
    p_ab = n_ab / n_total
    p_a_given_b = p_ab / p_b
    p_a_given_not_b = (n_a_not_b / n_not_b) if n_not_b > 0 else 0.0
    lift = (p_a_given_b / p_a) if p_a > 0 else None
    ci_low, ci_high = _wilson_ci(n_ab, n_b, alpha)

    # Independence check using 2x2 chi-square
    table_2x2 = np.array([[n_ab, n_b - n_ab], [n_a_not_b, n_not_b - n_a_not_b]])
    chi2_stat, p_indep, _, expected = stats.chi2_contingency(table_2x2)
    cochran_check = check_chi_square_expected(expected)
    independent = bool(p_indep >= alpha)

    # Chart comparing conditional probabilities across ALL values of cond_col
    groups = valid_df[cond_col].astype(str).unique().tolist()[:10]
    grp_probs = []
    grp_counts = []
    for g in groups:
        mg = valid_df[cond_col].astype(str) == g
        if id_col:
            dg = int(valid_df.loc[mg, id_col].nunique())
            ng = int(valid_df.loc[mg & mask_a, id_col].nunique())
        else:
            dg = int(mg.sum())
            ng = int((mg & mask_a).sum())
        grp_probs.append((ng / dg * 100.0) if dg else 0.0)
        grp_counts.append(dg)

    bar_colors = [_COLORS["primary"] if str(cond_val).lower() in g.lower() else "#94a3b8" for g in groups]
    fig = go.Figure(
        go.Bar(
            x=groups,
            y=grp_probs,
            text=[f"{p:.1f}%<br>(n={c:,})" for p, c in zip(grp_probs, grp_counts)],
            textposition="auto",
            marker_color=bar_colors,
            name=f"P({event_val} | {cond_col})",
        )
    )
    fig.add_hline(y=p_a * 100.0, line_dash="dash", line_color=_COLORS["danger"], annotation_text=f"Overall P({event_val}) = {p_a*100:.1f}%")
    plotly_fig = _apply_layout(
        fig,
        f"Conditional Probability: P({event_val} | {cond_col})",
        x_title=cond_col,
        y_title=f"P({event_val} | Group) (%)",
    )

    warnings_list = check_sample_size_warning(n_b)
    if missing_excluded > 0:
        warnings_list.append(f"{missing_excluded} rows with missing '{event_col}' or '{cond_col}' excluded.")

    return {
        "method_info": StatisticalMethodInfo(
            category="probability_analysis",
            method_name="Conditional Probability & Event Independence Check",
            formula=f"P({event_val} | {cond_val}) = P({event_val} ∩ {cond_val}) / P({cond_val})",
            probability_kind="empirical_actual",
            assumptions=[
                f"P({cond_val}) > 0 (here P({cond_val}) = {p_b:.4f}, n={n_b:,}).",
                "Actual empirical probability computed from complete-case records.",
                "Independence verified via 2×2 Chi-Square test.",
            ],
            assumption_checks=[cochran_check],
        ),
        "calculation": CalculationDetails(
            sample_size=n_b,
            total_rows_in_dataset=total_rows,
            missing_excluded=missing_excluded,
            unit_of_analysis=unit,
            formula_substituted=(
                f"P({event_val} ∩ {cond_val}) = {n_ab:,}/{n_total:,} = {p_ab:.4f} ;  "
                f"P({cond_val}) = {n_b:,}/{n_total:,} = {p_b:.4f} ;  "
                f"P({event_val} | {cond_val}) = {p_ab:.4f} / {p_b:.4f} = {p_a_given_b:.4f} ({p_a_given_b*100:.2f}%)"
            ),
            steps=[
                f"Total valid {unit}s: N = {n_total:,}.",
                f"Event B ({cond_col} = '{cond_val}'): n(B) = {n_b:,} → P(B) = {p_b:.4f} ({p_b*100:.2f}%).",
                f"Joint Event A ∩ B ({event_col} = '{event_val}' AND {cond_col} = '{cond_val}'): n(A ∩ B) = {n_ab:,} → P(A ∩ B) = {p_ab:.4f} ({p_ab*100:.2f}%).",
                f"Conditional P(A | B) = P(A ∩ B) / P(B) = {n_ab:,} / {n_b:,} = {p_a_given_b:.4f} ({p_a_given_b*100:.2f}%).",
                f"Baseline comparison: P(A overall) = {p_a*100:.2f}%, P(A | not B) = {p_a_given_not_b*100:.2f}%, Lift = {f'{lift:.2f}x' if lift else 'N/A'}.",
                f"Independence test (χ²): χ² = {chi2_stat:.3f}, p = {p_indep:.4f} → Events are {'INDEPENDENT' if independent else 'DEPENDENT'} at α={alpha}.",
            ],
            raw_metrics={
                "p_a_given_b": safe_float(p_a_given_b, 6),
                "p_ab": safe_float(p_ab, 6),
                "p_a": safe_float(p_a, 6),
                "p_b": safe_float(p_b, 6),
                "p_a_given_not_b": safe_float(p_a_given_not_b, 6),
                "n_ab": n_ab,
                "n_b": n_b,
                "n_a": n_a,
                "n_total": n_total,
                "lift": safe_float(lift, 4),
                "chi2": safe_float(chi2_stat, 4),
                "p_independence": safe_float(p_indep, 6),
                "independent": independent,
            },
        ),
        "result": ResultSummary(
            headline_value=f"P({event_val} | {cond_val}) = {p_a_given_b:.4f}",
            percentage=fmt_pct(p_a_given_b),
            key_metrics=[
                {"label": f"P({event_val} | {cond_val})", "value": fmt_pct(p_a_given_b)},
                {"label": f"P({event_val} ∩ {cond_val})", "value": fmt_pct(p_ab)},
                {"label": f"P({cond_val})", "value": fmt_pct(p_b)},
                {"label": f"Overall P({event_val})", "value": fmt_pct(p_a)},
                {"label": "Lift vs Baseline", "value": f"{lift:.2f}×" if lift else "N/A"},
                {"label": "95% Wilson CI", "value": f"[{ci_low*100:.1f}%, {ci_high*100:.1f}%]"},
            ],
            decision=(
                f"Dependent events: belonging to '{cond_val}' significantly alters probability of '{event_val}' (p={p_indep:.4f})."
                if not independent
                else f"No statistically significant dependence detected at α={alpha} (p={p_indep:.4f})."
            ),
            warnings=warnings_list,
        ),
        "visualization": VisualizationPayload(
            chart_type="bar",
            title=f"P({event_val} | {cond_col}) Across All Groups",
            plotly_figure=plotly_fig,
            table={
                "headers": [cond_col, f"Group n ({unit})", f"P({event_val} | Group)"],
                "rows": [[g, f"{c:,}", f"{p:.2f}%"] for g, c, p in zip(groups, grp_counts, grp_probs)],
            },
        ),
        "facts": {
            "kind": "conditional_probability",
            "event_col": event_col,
            "event_val": str(event_val),
            "cond_col": cond_col,
            "cond_val": str(cond_val),
            "p_a_given_b": fmt_pct(p_a_given_b),
            "p_ab": fmt_pct(p_ab),
            "p_a": fmt_pct(p_a),
            "p_b": fmt_pct(p_b),
            "p_a_given_not_b": fmt_pct(p_a_given_not_b),
            "n_ab": n_ab,
            "n_b": n_b,
            "n_total": n_total,
            "lift": safe_float(lift, 2),
            "p_independence": safe_float(p_indep, 6),
            "independent": independent,
        },
        "limitations": warnings_list,
    }


def _bayes_theorem(df: pd.DataFrame, plan: AnalysisPlan, alpha: float) -> dict[str, Any]:
    """Compute Bayes' Theorem P(H | E) = P(E | H) * P(H) / P(E) directly from data."""
    hyp_col = plan.params.get("event_col")
    hyp_val = plan.params.get("event_val")
    ev_col = plan.params.get("cond_col")
    ev_val = plan.params.get("cond_val")

    if not all([hyp_col, hyp_val, ev_col, ev_val]) or hyp_col not in df.columns or ev_col not in df.columns:
        return _make_limitation_bundle(
            "Bayes' theorem needs a hypothesis event H (column=value) and evidence event E (column=value).",
            [f"Available columns: {', '.join(df.columns.tolist())}"],
            len(df),
        )

    valid = df.dropna(subset=[hyp_col, ev_col])
    n = len(valid)
    mh = _match_value_mask(valid[hyp_col], str(hyp_val))
    me = _match_value_mask(valid[ev_col], str(ev_val))
    nh = int(mh.sum())
    ne = int(me.sum())
    nhe = int((mh & me).sum())

    if n == 0 or nh == 0 or ne == 0:
        return _make_limitation_bundle("One of the Bayes' theorem events has zero observations.", [], len(df))

    prior = nh / n
    likelihood = nhe / nh
    not_h_n = n - nh
    false_pos = ((ne - nhe) / not_h_n) if not_h_n > 0 else 0.0
    evidence = (likelihood * prior) + (false_pos * (1 - prior))
    posterior = (likelihood * prior) / evidence
    bayes_factor = (likelihood / false_pos) if false_pos > 0 else None

    fig = go.Figure(
        go.Bar(
            x=[f"Prior P({hyp_val})", f"Likelihood P({ev_val}|{hyp_val})", f"Evidence P({ev_val})", f"Posterior P({hyp_val}|{ev_val})"],
            y=[prior * 100, likelihood * 100, evidence * 100, posterior * 100],
            text=[fmt_pct(prior), fmt_pct(likelihood), fmt_pct(evidence), fmt_pct(posterior)],
            textposition="auto",
            marker_color=["#94a3b8", _COLORS["secondary"], _COLORS["accent"], _COLORS["primary"]],
        )
    )
    plotly_fig = _apply_layout(fig, f"Bayes' Theorem Update: P({hyp_val} | {ev_val})", y_title="Probability (%)")

    return {
        "method_info": StatisticalMethodInfo(
            category="probability_analysis",
            method_name="Bayes' Theorem (Empirical Bayesian Update)",
            formula="P(H | E) = [P(E | H) · P(H)] / [P(E | H)·P(H) + P(E | ¬H)·P(¬H)]",
            probability_kind="empirical_actual",
            assumptions=["All prior, likelihood, and marginal terms are empirically estimated from the uploaded dataset."],
            assumption_checks=[],
        ),
        "calculation": CalculationDetails(
            sample_size=n,
            total_rows_in_dataset=len(df),
            missing_excluded=len(df) - n,
            unit_of_analysis="row",
            formula_substituted=(
                f"P({hyp_val}|{ev_val}) = ({likelihood:.4f} × {prior:.4f}) / "
                f"({likelihood:.4f}×{prior:.4f} + {false_pos:.4f}×{1-prior:.4f}) = {posterior:.4f}"
            ),
            steps=[
                f"Prior P(H={hyp_val}) = {nh:,}/{n:,} = {prior:.4f} ({fmt_pct(prior)}).",
                f"Likelihood P(E={ev_val} | H={hyp_val}) = {nhe:,}/{nh:,} = {likelihood:.4f} ({fmt_pct(likelihood)}).",
                f"P(E={ev_val} | ¬H) = {ne - nhe:,}/{not_h_n:,} = {false_pos:.4f} ({fmt_pct(false_pos)}).",
                f"Marginal Evidence P(E) = {evidence:.4f} ({fmt_pct(evidence)}).",
                f"Posterior P(H | E) = {posterior:.4f} ({fmt_pct(posterior)}).",
            ],
            raw_metrics={"prior": safe_float(prior, 6), "likelihood": safe_float(likelihood, 6), "evidence": safe_float(evidence, 6), "posterior": safe_float(posterior, 6), "bayes_factor": safe_float(bayes_factor, 4)},
        ),
        "result": ResultSummary(
            headline_value=f"Posterior P({hyp_val} | {ev_val}) = {posterior:.4f}",
            percentage=fmt_pct(posterior),
            key_metrics=[
                {"label": "Prior P(H)", "value": fmt_pct(prior)},
                {"label": "Likelihood P(E|H)", "value": fmt_pct(likelihood)},
                {"label": "Evidence P(E)", "value": fmt_pct(evidence)},
                {"label": "Posterior P(H|E)", "value": fmt_pct(posterior)},
                {"label": "Bayes Factor", "value": f"{bayes_factor:.2f}" if bayes_factor else "∞"},
            ],
        ),
        "visualization": VisualizationPayload(chart_type="bar", title="Bayesian Belief Update", plotly_figure=plotly_fig),
        "facts": {"kind": "bayes_theorem", "hyp": f"{hyp_col}={hyp_val}", "ev": f"{ev_col}={ev_val}", "prior": fmt_pct(prior), "posterior": fmt_pct(posterior), "n": n},
        "limitations": check_sample_size_warning(n),
    }


def _expected_value(df: pd.DataFrame, plan: AnalysisPlan, alpha: float) -> dict[str, Any]:
    val_col = plan.params.get("value_col") or (plan.required_columns[0] if plan.required_columns else None)
    grp_col = plan.params.get("group_col")
    if not val_col or val_col not in df.columns:
        num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if not num_cols:
            return _make_limitation_bundle("No numeric outcome column found for expected value.", [], len(df))
        val_col = num_cols[0]

    valid = df.copy()
    valid[val_col] = pd.to_numeric(valid[val_col], errors="coerce")
    valid = valid.dropna(subset=[val_col])
    n = len(valid)
    if n == 0:
        return _make_limitation_bundle(f"No valid numeric values in '{val_col}'.", [], len(df))

    if grp_col and grp_col in valid.columns:
        valid = valid.dropna(subset=[grp_col])
        n = len(valid)
        stats_df = valid.groupby(grp_col)[val_col].agg(["count", "mean", "std"]).reset_index()
        stats_df["prob"] = stats_df["count"] / n
        stats_df["contribution"] = stats_df["prob"] * stats_df["mean"]
        ev_total = float(stats_df["contribution"].sum())
        rows = [
            [str(r[grp_col]), f"{int(r['count']):,}", fmt_pct(r["prob"]), fmt_num(r["mean"], 2), fmt_num(r["contribution"], 2)]
            for _, r in stats_df.iterrows()
        ]
        fig = go.Figure(
            go.Bar(
                x=stats_df[grp_col].astype(str).tolist(),
                y=stats_df["contribution"].tolist(),
                text=[fmt_num(v, 2) for v in stats_df["contribution"].tolist()],
                textposition="auto",
                marker_color=_COLORS["primary"],
            )
        )
        plotly_fig = _apply_layout(
            fig,
            f"Expected Value Contribution by {grp_col}: E[{val_col}] = {fmt_num(ev_total, 2)}",
            x_title=grp_col,
            y_title="P(g) × E[X | g]",
        )
        formula_sub = " + ".join([f"({r['prob']:.3f} × {r['mean']:.2f})" for _, r in stats_df.head(6).iterrows()]) + f" = {ev_total:,.2f}"
        table = {"headers": [grp_col, "n", "P(Group)", f"Avg {val_col}", "Contribution P×E"], "rows": rows}
    else:
        ev_total = float(valid[val_col].mean())
        std_val = float(valid[val_col].std(ddof=1)) if n > 1 else 0.0
        formula_sub = f"E[{val_col}] = Σ xᵢ · (1/{n:,}) = {valid[val_col].sum():,.2f} / {n:,} = {ev_total:,.2f} (SD={std_val:,.2f})"
        fig = go.Figure(go.Histogram(x=valid[val_col].tolist(), nbinsx=25, marker_color=_COLORS["primary"]))
        fig.add_vline(x=ev_total, line_dash="dash", line_color=_COLORS["danger"], annotation_text=f"E[X]={fmt_num(ev_total, 2)}")
        plotly_fig = _apply_layout(fig, f"Empirical Distribution & Expected Value of {val_col}", x_title=val_col, y_title="Count")
        table = {"headers": ["Metric", "Value"], "rows": [["E[X]", fmt_num(ev_total, 2)], ["Std Dev", fmt_num(std_val, 2)], ["n", f"{n:,}"]]}

    return {
        "method_info": StatisticalMethodInfo(
            category="probability_analysis",
            method_name="Expected Value (Law of Total Expectation)",
            formula="E[X] = Σ xᵢ · P(xᵢ)" if not grp_col else "E[X] = Σ E[X | g] · P(g)",
            probability_kind="empirical_actual",
            assumptions=["Empirical frequencies estimate true outcome probabilities."],
            assumption_checks=[],
        ),
        "calculation": CalculationDetails(
            sample_size=n,
            total_rows_in_dataset=len(df),
            missing_excluded=len(df) - n,
            unit_of_analysis="row",
            formula_substituted=formula_sub,
            steps=[f"Used n={n:,} valid records for '{val_col}'.", f"Computed probability-weighted expected value: E[{val_col}] = {fmt_num(ev_total, 2)}."],
            raw_metrics={"expected_value": safe_float(ev_total, 4), "value_col": val_col, "group_col": grp_col},
        ),
        "result": ResultSummary(
            headline_value=f"E[{val_col}] = {fmt_num(ev_total, 2)}",
            key_metrics=[{"label": f"Expected {val_col}", "value": fmt_num(ev_total, 2)}, {"label": "Sample Size (n)", "value": f"{n:,}"}],
        ),
        "visualization": VisualizationPayload(chart_type="bar", title=f"Expected Value of {val_col}", plotly_figure=plotly_fig, table=table),
        "facts": {"kind": "expected_value", "value_col": val_col, "group_col": grp_col, "expected_value": safe_float(ev_total, 4), "n": n},
        "limitations": check_sample_size_warning(n),
    }


def _probability_distribution(df: pd.DataFrame, plan: AnalysisPlan, alpha: float) -> dict[str, Any]:
    col = plan.params.get("column") or (plan.required_columns[0] if plan.required_columns else None)
    if not col or col not in df.columns:
        nums = df.select_dtypes(include=[np.number]).columns.tolist()
        if not nums:
            return _make_limitation_bundle("No numeric column found for probability distribution fitting.", [], len(df))
        col = nums[0]

    clean = pd.to_numeric(df[col], errors="coerce").dropna()
    n = len(clean)
    if n < 5:
        return _make_limitation_bundle(f"Need at least 5 numeric values in '{col}' to fit a distribution.", [], len(df))

    mu, sigma = float(clean.mean()), float(clean.std(ddof=1))
    ks_stat, ks_p = stats.kstest(clean, stats.norm(loc=mu, scale=max(sigma, 1e-9)).cdf)
    norm_check = check_normality(clean, label=col)

    x_grid = np.linspace(float(clean.min()), float(clean.max()), 150)
    pdf = stats.norm.pdf(x_grid, loc=mu, scale=max(sigma, 1e-9))

    fig = go.Figure()
    fig.add_trace(
        go.Histogram(x=clean.tolist(), histnorm="probability density", nbinsx=30, name="Observed Density", marker_color=_COLORS["primary"], opacity=0.65)
    )
    fig.add_trace(
        go.Scatter(x=x_grid.tolist(), y=pdf.tolist(), mode="lines", name=f"Normal Fit (μ={fmt_num(mu, 1)}, σ={fmt_num(sigma, 1)})", line=dict(color=_COLORS["danger"], width=2.5))
    )
    plotly_fig = _apply_layout(fig, f"Observed vs Theoretical Normal Distribution — {col}", x_title=col, y_title="Density")

    return {
        "method_info": StatisticalMethodInfo(
            category="probability_analysis",
            method_name="Probability Distribution Fitting (Normal + KS Goodness-of-Fit)",
            formula="f(x) = [1 / (σ√2π)] · exp(-½((x - μ)/σ)²)",
            probability_kind="theoretical_distribution",
            assumptions=["Theoretical Normal PDF fitted using sample mean (μ̂) and std dev (σ̂)."],
            assumption_checks=[norm_check],
        ),
        "calculation": CalculationDetails(
            sample_size=n,
            total_rows_in_dataset=len(df),
            missing_excluded=len(df) - n,
            unit_of_analysis="row",
            formula_substituted=f"N(μ̂={mu:,.2f}, σ̂={sigma:,.2f}) ;  KS stat = {ks_stat:.4f}, p = {ks_p:.4e}",
            steps=[
                f"Estimated parameters on n={n:,}: μ̂ = {mu:,.2f}, σ̂ = {sigma:,.2f}.",
                f"1-SD interval [μ-σ, μ+σ] = [{mu-sigma:,.2f}, {mu+sigma:,.2f}].",
                f"Kolmogorov-Smirnov test vs Normal: D = {ks_stat:.4f}, p = {ks_p:.4e}.",
            ],
            raw_metrics={"mu": safe_float(mu, 4), "sigma": safe_float(sigma, 4), "ks_stat": safe_float(ks_stat, 4), "ks_p": safe_float(ks_p, 6)},
        ),
        "result": ResultSummary(
            headline_value=f"N(μ={fmt_num(mu, 2)}, σ={fmt_num(sigma, 2)})",
            key_metrics=[
                {"label": "Mean (μ̂)", "value": fmt_num(mu, 2)},
                {"label": "Std Dev (σ̂)", "value": fmt_num(sigma, 2)},
                {"label": "KS Statistic", "value": f"{ks_stat:.4f}"},
                {"label": "KS P-value", "value": f"{ks_p:.4f}"},
                {"label": "Type", "value": "Theoretical Fit"},
            ],
            decision="Data closely follows Normal distribution" if ks_p >= alpha else "Data significantly deviates from Normal distribution",
        ),
        "visualization": VisualizationPayload(chart_type="histogram", title=f"Distribution Fit: {col}", plotly_figure=plotly_fig),
        "facts": {"kind": "probability_distribution", "column": col, "mu": safe_float(mu, 2), "sigma": safe_float(sigma, 2), "ks_p": safe_float(ks_p, 6), "n": n},
        "limitations": ["Theoretical distribution fit assumes unimodal continuous values; check KS/Shapiro results before using z-scores."],
    }


def _hypothesis_t_test(df: pd.DataFrame, plan: AnalysisPlan, alpha: float) -> dict[str, Any]:
    """Two-sample Welch's t-test (or 1-sample t-test) with H0/H1, checks, Cohen's d, CI."""
    metric_col = plan.params.get("metric_col")
    group_col = plan.params.get("group_col")
    group_a_val = plan.params.get("group_a")
    group_b_val = plan.params.get("group_b")
    pop_mean = plan.params.get("pop_mean")
    alternative = plan.params.get("alternative", "two-sided")

    if not metric_col or metric_col not in df.columns:
        return _make_limitation_bundle("Could not identify numeric metric column for t-test.", [], len(df))

    # One-sample t-test branch
    if pop_mean is not None and not group_col:
        clean = pd.to_numeric(df[metric_col], errors="coerce").dropna()
        n = len(clean)
        if n < 2:
            return _make_limitation_bundle(f"Need at least 2 valid values in '{metric_col}'.", [], len(df))
        t_stat, p_val = stats.ttest_1samp(clean, popmean=float(pop_mean), alternative=alternative)
        mean_val = float(clean.mean())
        se = float(clean.std(ddof=1) / np.sqrt(n))
        t_crit = stats.t.ppf(1 - alpha / 2, df=n - 1)
        ci_low, ci_high = mean_val - t_crit * se, mean_val + t_crit * se
        reject = bool(p_val < alpha)
        norm_check = check_normality(clean, label=metric_col)
        fig = go.Figure(go.Histogram(x=clean.tolist(), nbinsx=25, marker_color=_COLORS["primary"], opacity=0.75))
        fig.add_vline(x=mean_val, line_color=_COLORS["secondary"], line_width=2.5, annotation_text=f"Sample Mean={fmt_num(mean_val, 2)}")
        fig.add_vline(x=float(pop_mean), line_dash="dash", line_color=_COLORS["danger"], line_width=2.5, annotation_text=f"H0 μ₀={fmt_num(pop_mean, 2)}")
        plotly_fig = _apply_layout(fig, f"One-Sample T-Test: {metric_col} vs {fmt_num(pop_mean, 2)}", x_title=metric_col, y_title="Count")
        return {
            "method_info": StatisticalMethodInfo(
                category="statistical_inference",
                method_name="One-Sample Student's T-Test",
                formula="t = (x̄ - μ₀) / (s / √n)",
                assumptions=["Observations are independent.", "Data is approximately normal (or n ≥ 30 by CLT)."],
                assumption_checks=[norm_check],
            ),
            "calculation": CalculationDetails(
                sample_size=n,
                total_rows_in_dataset=len(df),
                missing_excluded=len(df) - n,
                formula_substituted=f"t = ({mean_val:,.2f} - {float(pop_mean):,.2f}) / {se:,.4f} = {t_stat:.4f}",
                steps=[
                    f"H₀: μ = {pop_mean} vs H₁: μ ≠ {pop_mean} (α = {alpha}).",
                    f"Sample mean = {mean_val:,.2f}, SD = {clean.std(ddof=1):,.2f}, SE = {se:,.4f}, df = {n-1}.",
                    f"t = {t_stat:.4f}, p-value = {p_val:.4e}, 95% CI = [{ci_low:,.2f}, {ci_high:,.2f}].",
                ],
                raw_metrics={"t_stat": safe_float(t_stat, 4), "p_value": safe_float(p_val, 8), "mean": safe_float(mean_val, 4), "pop_mean": float(pop_mean), "reject_h0": reject},
            ),
            "result": ResultSummary(
                headline_value=f"t = {t_stat:.4f}, p = {p_val:.4e}",
                key_metrics=[
                    {"label": "Sample Mean", "value": fmt_num(mean_val, 2)},
                    {"label": "H₀ Benchmark", "value": fmt_num(pop_mean, 2)},
                    {"label": "t-statistic", "value": f"{t_stat:.4f}"},
                    {"label": "p-value", "value": "< 0.0001" if p_val < 0.0001 else f"{p_val:.4f}"},
                    {"label": "95% CI", "value": f"[{fmt_num(ci_low, 2)}, {fmt_num(ci_high, 2)}]"},
                ],
                decision="Reject H₀" if reject else "Fail to reject H₀",
            ),
            "visualization": VisualizationPayload(chart_type="histogram", title=f"One-Sample T-Test: {metric_col}", plotly_figure=plotly_fig),
            "facts": {"kind": "t_test_1samp", "metric_col": metric_col, "mean": safe_float(mean_val, 2), "pop_mean": float(pop_mean), "t_stat": safe_float(t_stat, 4), "p_value": safe_float(p_val, 8), "reject_h0": reject, "alpha": alpha, "n": n},
            "limitations": check_sample_size_warning(n),
        }

    # Two-sample Welch's t-test branch
    if not group_col or group_col not in df.columns:
        # Special case: numeric Discount column binarized (>0 vs ==0)
        if "discount" in metric_col.lower():
            return _make_limitation_bundle("Please specify a grouping column (like Discount_Applied or Region).", [], len(df))
        disc_candidates = [c for c in df.columns if "discount" in c.lower()]
        if disc_candidates:
            group_col = disc_candidates[0]
        else:
            return _make_limitation_bundle(f"Need a grouping column to compare '{metric_col}' between two groups.", [], len(df))

    work = df[[group_col, metric_col]].copy()
    work[metric_col] = pd.to_numeric(work[metric_col], errors="coerce")
    work = work.dropna()
    total_rows = len(df)
    missing_excluded = total_rows - len(work)

    # Support binarizing numeric discount column automatically (> 0 vs == 0)
    if pd.api.types.is_numeric_dtype(work[group_col]) and work[group_col].nunique() > 2:
        grp_series = np.where(work[group_col] > 0, f"{group_col} > 0", f"{group_col} = 0")
        work["_grp"] = grp_series
        label_a, label_b = f"{group_col} > 0", f"{group_col} = 0"
        ga = work.loc[work["_grp"] == label_a, metric_col].to_numpy()
        gb = work.loc[work["_grp"] == label_b, metric_col].to_numpy()
        group_display = f"{group_col} (Applied vs None)"
    else:
        uniq = work[group_col].astype(str).unique().tolist()
        if group_a_val and group_b_val:
            mask_a = _match_value_mask(work[group_col], str(group_a_val))
            mask_b = _match_value_mask(work[group_col], str(group_b_val))
            label_a, label_b = str(group_a_val), str(group_b_val)
            ga = work.loc[mask_a, metric_col].to_numpy()
            gb = work.loc[mask_b, metric_col].to_numpy()
        elif len(uniq) == 2:
            # Prefer Yes/True/1 as Group A for natural uplift phrasing
            uniq_sorted = sorted(uniq, key=lambda v: 0 if str(v).lower() in ("yes", "true", "1", "discounted") else 1)
            label_a, label_b = uniq_sorted[0], uniq_sorted[1]
            ga = work.loc[work[group_col].astype(str) == label_a, metric_col].to_numpy()
            gb = work.loc[work[group_col].astype(str) == label_b, metric_col].to_numpy()
        else:
            # More than 2 groups and none specified -> redirect to ANOVA automatically!
            return _anova_test(df, AnalysisPlan(
                category="statistical_inference",
                method="anova_test",
                intent_summary=f"Auto-selected ANOVA since '{group_col}' has {len(uniq)} groups.",
                required_columns=[group_col, metric_col],
                params={"group_col": group_col, "metric_col": metric_col},
                planner_source=plan.planner_source,
            ), alpha)
        group_display = group_col

    na, nb = len(ga), len(gb)
    if na < 2 or nb < 2:
        return _make_limitation_bundle(
            f"Insufficient group sizes for t-test: {label_a} (n={na}), {label_b} (n={nb}).",
            ["Each group requires at least 2 numeric observations."],
            total_rows,
        )

    mean_a, mean_b = float(np.mean(ga)), float(np.mean(gb))
    std_a, std_b = float(np.std(ga, ddof=1)), float(np.std(gb, ddof=1))
    diff = mean_a - mean_b
    pct_diff = (diff / mean_b * 100.0) if mean_b != 0 else None

    # Welch's t-test (robust to unequal variances)
    t_stat, p_val = stats.ttest_ind(ga, gb, equal_var=False, alternative=alternative)
    se_diff = np.sqrt(std_a**2 / na + std_b**2 / nb)
    df_welch = (std_a**2 / na + std_b**2 / nb) ** 2 / (
        (std_a**2 / na) ** 2 / max(na - 1, 1) + (std_b**2 / nb) ** 2 / max(nb - 1, 1)
    )
    t_crit = stats.t.ppf(1 - alpha / 2, df=df_welch)
    ci_low, ci_high = diff - t_crit * se_diff, diff + t_crit * se_diff
    d_val = _cohens_d(ga, gb)
    reject = bool(p_val < alpha)

    # Non-parametric Mann-Whitney U robustness check
    u_stat, p_mw = stats.mannwhitneyu(ga, gb, alternative=alternative)

    norm_a = check_normality(pd.Series(ga), label=label_a)
    norm_b = check_normality(pd.Series(gb), label=label_b)
    levene = check_equal_variance(pd.Series(ga), pd.Series(gb), (label_a, label_b))

    alt_symbol = {"two-sided": "≠", "greater": ">", "less": "<"}.get(alternative, "≠")
    h0_text = f"H₀: μ({label_a}) = μ({label_b})" if alternative == "two-sided" else (
        f"H₀: μ({label_a}) ≤ μ({label_b})" if alternative == "greater" else f"H₀: μ({label_a}) ≥ μ({label_b})"
    )
    h1_text = f"H₁: μ({label_a}) {alt_symbol} μ({label_b})"

    # Grouped boxplot + mean marker
    fig = go.Figure()
    fig.add_trace(go.Box(y=ga.tolist(), name=f"{label_a} (n={na:,})", marker_color=_COLORS["primary"], boxmean="sd"))
    fig.add_trace(go.Box(y=gb.tolist(), name=f"{label_b} (n={nb:,})", marker_color=_COLORS["muted"], boxmean="sd"))
    plotly_fig = _apply_layout(
        fig,
        f"Welch's T-Test: {metric_col} by {group_display} (p = {p_val:.4e})",
        x_title=group_display,
        y_title=metric_col,
    )

    warnings_list = check_sample_size_warning(min(na, nb))
    if missing_excluded > 0:
        warnings_list.append(f"{missing_excluded} rows with missing values excluded.")
    if norm_a.get("passed") is False or norm_b.get("passed") is False:
        warnings_list.append(
            f"Skewed/non-normal data detected; Mann-Whitney U robustness test confirms p = {p_mw:.4e}."
        )
    warnings_list.append("Observational comparison: statistical significance shows difference, not necessarily pure causation without randomization.")

    return {
        "method_info": StatisticalMethodInfo(
            category="statistical_inference",
            method_name=f"Welch's Two-Sample T-Test ({alternative})",
            formula="t = (x̄₁ - x̄₂) / √(s₁²/n₁ + s₂²/n₂)",
            probability_kind="not_applicable",
            assumptions=[
                "Groups are independent random samples.",
                "Welch's correction does NOT require equal variances.",
                "Normal distribution within groups (protected by CLT when n₁, n₂ ≥ 30).",
                "Mann-Whitney U provided alongside as a non-parametric check.",
            ],
            assumption_checks=[norm_a, norm_b, levene],
        ),
        "calculation": CalculationDetails(
            sample_size=na + nb,
            total_rows_in_dataset=total_rows,
            missing_excluded=missing_excluded,
            unit_of_analysis="row",
            formula_substituted=(
                f"t = ({mean_a:,.2f} - {mean_b:,.2f}) / √({std_a**2:,.2f}/{na:,} + {std_b**2:,.2f}/{nb:,}) "
                f"= {diff:,.2f} / {se_diff:,.4f} = {t_stat:.4f} (Welch df = {df_welch:.1f})"
            ),
            steps=[
                f"{h0_text}  vs  {h1_text}  (α = {alpha}).",
                f"Group '{label_a}': n₁ = {na:,}, Mean = {mean_a:,.2f}, SD = {std_a:,.2f}.",
                f"Group '{label_b}': n₂ = {nb:,}, Mean = {mean_b:,.2f}, SD = {std_b:,.2f}.",
                f"Difference (μ₁ - μ₂) = {diff:,.2f} ({f'{pct_diff:+.2f}%' if pct_diff is not None else 'N/A'}), 95% CI = [{ci_low:,.2f}, {ci_high:,.2f}].",
                f"Test statistic: t = {t_stat:.4f}, df = {df_welch:.1f}, p-value = {p_val:.4e}.",
                f"Effect size (Cohen's d) = {d_val:.3f}; Non-parametric Mann-Whitney U p = {p_mw:.4e}.",
                f"Decision: Since p ({p_val:.4e}) {'<' if reject else '≥'} α ({alpha}), {'REJECT H₀' if reject else 'FAIL TO REJECT H₀'}.",
            ],
            raw_metrics={
                "metric_col": metric_col,
                "group_col": group_display,
                "label_a": label_a,
                "label_b": label_b,
                "n_a": na,
                "n_b": nb,
                "mean_a": safe_float(mean_a, 4),
                "mean_b": safe_float(mean_b, 4),
                "std_a": safe_float(std_a, 4),
                "std_b": safe_float(std_b, 4),
                "diff": safe_float(diff, 4),
                "pct_diff": safe_float(pct_diff, 2),
                "t_stat": safe_float(t_stat, 4),
                "df": safe_float(df_welch, 2),
                "p_value": safe_float(p_val, 8),
                "cohens_d": safe_float(d_val, 4),
                "ci_low": safe_float(ci_low, 4),
                "ci_high": safe_float(ci_high, 4),
                "mann_whitney_p": safe_float(p_mw, 8),
                "reject_h0": reject,
                "h0": h0_text,
                "h1": h1_text,
            },
        ),
        "result": ResultSummary(
            headline_value=f"t = {t_stat:.4f}, p = {'< 0.0001' if p_val < 0.0001 else f'{p_val:.4f}'}",
            percentage=f"{pct_diff:+.2f}% difference" if pct_diff is not None else None,
            key_metrics=[
                {"label": f"Mean ({label_a})", "value": fmt_num(mean_a, 2)},
                {"label": f"Mean ({label_b})", "value": fmt_num(mean_b, 2)},
                {"label": "Difference", "value": f"{diff:+,.2f}"},
                {"label": "t-statistic", "value": f"{t_stat:.4f}"},
                {"label": "p-value", "value": "< 0.0001" if p_val < 0.0001 else f"{p_val:.4f}"},
                {"label": "Cohen's d", "value": f"{d_val:.3f}"},
            ],
            decision=(
                f"REJECT H₀ (α={alpha}): Statistically significant evidence that {metric_col} differs between {label_a} and {label_b}."
                if reject
                else f"FAIL TO REJECT H₀ (α={alpha}): Insufficient evidence of a significant difference in {metric_col}."
            ),
            warnings=warnings_list,
        ),
        "visualization": VisualizationPayload(
            chart_type="boxplot",
            title=f"{metric_col}: {label_a} vs {label_b}",
            plotly_figure=plotly_fig,
            table={
                "headers": ["Group", "n", "Mean", "Std Dev", "95% CI of Mean"],
                "rows": [
                    [label_a, f"{na:,}", fmt_num(mean_a, 2), fmt_num(std_a, 2), f"[{fmt_num(mean_a - 1.96*std_a/np.sqrt(na), 2)}, {fmt_num(mean_a + 1.96*std_a/np.sqrt(na), 2)}]"],
                    [label_b, f"{nb:,}", fmt_num(mean_b, 2), fmt_num(std_b, 2), f"[{fmt_num(mean_b - 1.96*std_b/np.sqrt(nb), 2)}, {fmt_num(mean_b + 1.96*std_b/np.sqrt(nb), 2)}]"],
                ],
            },
        ),
        "facts": {
            "kind": "t_test_2samp",
            "metric_col": metric_col,
            "group_col": group_display,
            "label_a": label_a,
            "label_b": label_b,
            "n_a": na,
            "n_b": nb,
            "mean_a": safe_float(mean_a, 2),
            "mean_b": safe_float(mean_b, 2),
            "diff": safe_float(diff, 2),
            "pct_diff": safe_float(pct_diff, 2),
            "t_stat": safe_float(t_stat, 4),
            "p_value": safe_float(p_val, 8),
            "cohens_d": safe_float(d_val, 3),
            "mann_whitney_p": safe_float(p_mw, 8),
            "reject_h0": reject,
            "alpha": alpha,
            "h0": h0_text,
            "h1": h1_text,
        },
        "limitations": warnings_list,
    }


def _hypothesis_z_test(df: pd.DataFrame, plan: AnalysisPlan, alpha: float) -> dict[str, Any]:
    """Two-proportion Z-test or 1-sample/2-sample Z-test."""
    metric_col = plan.params.get("metric_col")
    group_col = plan.params.get("group_col")

    # If a numeric metric with large sample is given, run asymptotic Z-test for difference in means
    if metric_col and metric_col in df.columns and pd.api.types.is_numeric_dtype(df[metric_col]) and df[metric_col].nunique() > 2:
        if group_col and group_col in df.columns:
            work = df[[group_col, metric_col]].dropna()
            uniq = work[group_col].astype(str).unique().tolist()
            if len(uniq) >= 2:
                la, lb = uniq[0], uniq[1]
                ga = pd.to_numeric(work.loc[work[group_col].astype(str) == la, metric_col], errors="coerce").dropna().to_numpy()
                gb = pd.to_numeric(work.loc[work[group_col].astype(str) == lb, metric_col], errors="coerce").dropna().to_numpy()
                if len(ga) >= 2 and len(gb) >= 2:
                    se = np.sqrt(np.var(ga, ddof=1) / len(ga) + np.var(gb, ddof=1) / len(gb))
                    diff = float(np.mean(ga) - np.mean(gb))
                    z_stat = float(diff / se) if se > 0 else 0.0
                    p_val = float(2 * (1 - stats.norm.cdf(abs(z_stat))))
                    reject = p_val < alpha
                    z_grid = np.linspace(-4, 4, 200)
                    fig = go.Figure(go.Scatter(x=z_grid.tolist(), y=stats.norm.pdf(z_grid).tolist(), mode="lines", name="Standard Normal N(0,1)", line=dict(color=_COLORS["primary"])))
                    fig.add_vline(x=float(np.clip(z_stat, -3.9, 3.9)), line_color=_COLORS["danger"], line_width=2.5, annotation_text=f"z={z_stat:.2f}")
                    plotly_fig = _apply_layout(fig, f"Two-Sample Z-Test: {metric_col} ({la} vs {lb})", x_title="Z-score", y_title="Density")
                    return {
                        "method_info": StatisticalMethodInfo(
                            category="statistical_inference",
                            method_name="Two-Sample Z-Test (Large Sample Approximation)",
                            formula="z = (x̄₁ - x̄₂) / √(s₁²/n₁ + s₂²/n₂)",
                            assumptions=["Independent samples.", "Large sample size (n₁, n₂ ≥ 30) justifies normal approximation."],
                        ),
                        "calculation": CalculationDetails(
                            sample_size=len(ga) + len(gb),
                            total_rows_in_dataset=len(df),
                            formula_substituted=f"z = ({np.mean(ga):,.2f} - {np.mean(gb):,.2f}) / {se:,.4f} = {z_stat:.4f}",
                            steps=[f"n₁({la})={len(ga):,}, n₂({lb})={len(gb):,}.", f"z = {z_stat:.4f}, p-value = {p_val:.4e}."],
                            raw_metrics={"z_stat": safe_float(z_stat, 4), "p_value": safe_float(p_val, 8), "diff": safe_float(diff, 4), "reject_h0": reject},
                        ),
                        "result": ResultSummary(
                            headline_value=f"z = {z_stat:.4f}, p = {p_val:.4e}",
                            key_metrics=[{"label": "Z-statistic", "value": f"{z_stat:.4f}"}, {"label": "p-value", "value": "< 0.0001" if p_val < 0.0001 else f"{p_val:.4f}"}, {"label": "Diff", "value": fmt_num(diff, 2)}],
                            decision="Reject H₀" if reject else "Fail to reject H₀",
                        ),
                        "visualization": VisualizationPayload(chart_type="distribution", title="Z-Test Critical Region", plotly_figure=plotly_fig),
                        "facts": {"kind": "z_test", "z_stat": safe_float(z_stat, 4), "p_value": safe_float(p_val, 8), "reject_h0": reject, "alpha": alpha, "n": len(ga) + len(gb)},
                        "limitations": check_sample_size_warning(min(len(ga), len(gb))),
                    }

    # Otherwise attempt 2-proportion Z-test on binary target
    from statsmodels.stats.proportion import proportions_ztest

    target = plan.params.get("event_col") or metric_col
    grp = group_col or plan.params.get("cond_col")
    if not target or not grp or target not in df.columns or grp not in df.columns:
        return _make_limitation_bundle("Z-test requires either a numeric metric + group, or a binary outcome + 2-level group.", [], len(df))

    valid = df[[grp, target]].dropna()
    uniq_g = valid[grp].astype(str).unique().tolist()
    if len(uniq_g) < 2:
        return _make_limitation_bundle("Grouping column needs at least 2 distinct values for Z-test.", [], len(df))

    la, lb = uniq_g[0], uniq_g[1]
    ev_val = plan.params.get("event_val") or str(valid[target].value_counts().index[0])
    ma = valid[grp].astype(str) == la
    mb = valid[grp].astype(str) == lb
    me = _match_value_mask(valid[target], str(ev_val))
    count = np.array([int((ma & me).sum()), int((mb & me).sum())])
    nobs = np.array([int(ma.sum()), int(mb.sum())])
    z_stat, p_val = proportions_ztest(count, nobs)
    pa, pb = count[0] / nobs[0], count[1] / nobs[1]
    reject = bool(p_val < alpha)

    fig = go.Figure(go.Bar(x=[la, lb], y=[pa * 100, pb * 100], text=[fmt_pct(pa), fmt_pct(pb)], textposition="auto", marker_color=[_COLORS["primary"], _COLORS["secondary"]]))
    plotly_fig = _apply_layout(fig, f"Two-Proportion Z-Test: P({ev_val}) by {grp}", y_title="Proportion (%)")

    return {
        "method_info": StatisticalMethodInfo(
            category="statistical_inference",
            method_name="Two-Proportion Z-Test",
            formula="z = (p̂₁ - p̂₂) / √[p̂(1-p̂)(1/n₁ + 1/n₂)]",
            probability_kind="empirical_actual",
            assumptions=["Independent binomial samples.", "np̂ ≥ 5 and n(1-p̂) ≥ 5 in each group."],
        ),
        "calculation": CalculationDetails(
            sample_size=int(nobs.sum()),
            total_rows_in_dataset=len(df),
            formula_substituted=f"z = ({pa:.4f} - {pb:.4f}) / SE = {z_stat:.4f}",
            steps=[f"p̂₁({la}) = {count[0]}/{nobs[0]} = {fmt_pct(pa)}, p̂₂({lb}) = {count[1]}/{nobs[1]} = {fmt_pct(pb)}.", f"z = {z_stat:.4f}, p = {p_val:.4e}."],
            raw_metrics={"z_stat": safe_float(z_stat, 4), "p_value": safe_float(p_val, 8), "p1": safe_float(pa, 4), "p2": safe_float(pb, 4)},
        ),
        "result": ResultSummary(
            headline_value=f"z = {z_stat:.4f}, p = {p_val:.4e}",
            key_metrics=[{"label": la, "value": fmt_pct(pa)}, {"label": lb, "value": fmt_pct(pb)}, {"label": "p-value", "value": f"{p_val:.4f}"}],
            decision="Reject H₀" if reject else "Fail to reject H₀",
        ),
        "visualization": VisualizationPayload(chart_type="bar", title="Proportion Comparison", plotly_figure=plotly_fig),
        "facts": {"kind": "z_test_prop", "z_stat": safe_float(z_stat, 4), "p_value": safe_float(p_val, 8), "reject_h0": reject, "alpha": alpha, "n": int(nobs.sum())},
        "limitations": check_sample_size_warning(int(nobs.min())),
    }


def _chi_square_test(df: pd.DataFrame, plan: AnalysisPlan, alpha: float) -> dict[str, Any]:
    cols = [c for c in plan.required_columns if c in df.columns]
    if len(cols) < 2:
        cats = [c for c in df.columns if df[c].nunique(dropna=True) <= 20]
        if len(cats) < 2:
            return _make_limitation_bundle("Chi-square test requires two categorical columns.", [], len(df))
        cols = cats[:2]

    c1, c2 = cols[0], cols[1]
    valid = df[[c1, c2]].dropna()
    n = len(valid)
    missing_excluded = len(df) - n
    ct = pd.crosstab(valid[c1], valid[c2])
    if ct.shape[0] < 2 or ct.shape[1] < 2:
        return _make_limitation_bundle(f"Both '{c1}' and '{c2}' must have at least 2 distinct categories.", [], len(df))

    chi2_stat, p_val, dof, expected = stats.chi2_contingency(ct)
    v_val = _cramers_v(float(chi2_stat), n, ct.shape[0], ct.shape[1])
    cochran = check_chi_square_expected(expected)
    reject = bool(p_val < alpha)

    # Normalized row percentages heatmap
    pct_ct = ct.div(ct.sum(axis=1), axis=0) * 100.0
    fig = go.Figure(
        data=go.Heatmap(
            z=pct_ct.values.tolist(),
            x=[str(x) for x in pct_ct.columns.tolist()],
            y=[str(y) for y in pct_ct.index.tolist()],
            colorscale="Blues",
            text=[[f"{pct_ct.iloc[i, j]:.1f}%<br>({ct.iloc[i, j]})" for j in range(ct.shape[1])] for i in range(ct.shape[0])],
            texttemplate="%{text}",
            colorbar=dict(title="Row %"),
        )
    )
    plotly_fig = _apply_layout(fig, f"Chi-Square Contingency: {c1} × {c2} (p = {p_val:.4e})", x_title=c2, y_title=c1, height=400)

    return {
        "method_info": StatisticalMethodInfo(
            category="statistical_inference",
            method_name="Chi-Square Test of Independence",
            formula="χ² = Σ [(Oᵢⱼ - Eᵢⱼ)² / Eᵢⱼ]  ;  df = (r - 1)(c - 1)  ;  Cramér's V = √[χ² / (n·min(r-1,c-1))]",
            assumptions=[
                "Observations are independent.",
                "Expected frequency ≥ 5 in at least 80% of cells and ≥ 1 in all cells (Cochran's rule).",
            ],
            assumption_checks=[cochran],
        ),
        "calculation": CalculationDetails(
            sample_size=n,
            total_rows_in_dataset=len(df),
            missing_excluded=missing_excluded,
            formula_substituted=f"χ² = {chi2_stat:.4f}, df = ({ct.shape[0]}-1)({ct.shape[1]}-1) = {dof}, p = {p_val:.4e}",
            steps=[
                f"H₀: '{c1}' and '{c2}' are independent  vs  H₁: '{c1}' and '{c2}' are associated (α={alpha}).",
                f"Built {ct.shape[0]}×{ct.shape[1]} contingency table across n={n:,} complete observations.",
                f"χ² = {chi2_stat:.4f}, df = {dof}, p-value = {p_val:.4e}, Cramér's V = {v_val:.4f}.",
            ],
            raw_metrics={"chi2": safe_float(chi2_stat, 4), "p_value": safe_float(p_val, 8), "dof": int(dof), "cramers_v": safe_float(v_val, 4), "reject_h0": reject},
        ),
        "result": ResultSummary(
            headline_value=f"χ² = {chi2_stat:.4f}, p = {'< 0.0001' if p_val < 0.0001 else f'{p_val:.4f}'}",
            key_metrics=[
                {"label": "χ² Statistic", "value": f"{chi2_stat:.4f}"},
                {"label": "Degrees of Freedom", "value": str(dof)},
                {"label": "p-value", "value": "< 0.0001" if p_val < 0.0001 else f"{p_val:.4f}"},
                {"label": "Cramér's V", "value": f"{v_val:.3f}"},
                {"label": "Sample Size (n)", "value": f"{n:,}"},
            ],
            decision=(
                f"REJECT H₀: '{c1}' and '{c2}' are significantly associated (dependent)."
                if reject
                else f"FAIL TO REJECT H₀: No significant association found between '{c1}' and '{c2}'."
            ),
            warnings=[] if cochran.get("passed") else [cochran["note"]],
        ),
        "visualization": VisualizationPayload(
            chart_type="heatmap",
            title=f"Contingency Table: {c1} vs {c2}",
            plotly_figure=plotly_fig,
            table={"headers": [c1] + [str(c) for c in ct.columns], "rows": [[str(idx)] + [str(v) for v in ct.loc[idx].tolist()] for idx in ct.index]},
        ),
        "facts": {"kind": "chi_square", "col_1": c1, "col_2": c2, "chi2": safe_float(chi2_stat, 4), "p_value": safe_float(p_val, 8), "dof": int(dof), "cramers_v": safe_float(v_val, 3), "reject_h0": reject, "alpha": alpha, "n": n},
        "limitations": [] if cochran.get("passed") else [cochran["note"]],
    }


def _anova_test(df: pd.DataFrame, plan: AnalysisPlan, alpha: float) -> dict[str, Any]:
    group_col = plan.params.get("group_col")
    metric_col = plan.params.get("metric_col")
    if not group_col or not metric_col or group_col not in df.columns or metric_col not in df.columns:
        return _make_limitation_bundle("ANOVA requires one categorical grouping column and one numeric outcome column.", [], len(df))

    work = df[[group_col, metric_col]].copy()
    work[metric_col] = pd.to_numeric(work[metric_col], errors="coerce")
    work = work.dropna()
    n = len(work)
    missing_excluded = len(df) - n

    grouped = [grp[metric_col].to_numpy() for _, grp in work.groupby(group_col) if len(grp) >= 2]
    labels = [str(name) for name, grp in work.groupby(group_col) if len(grp) >= 2]
    if len(grouped) < 2:
        return _make_limitation_bundle(f"Need at least 2 groups in '{group_col}' with ≥2 observations each.", [], len(df))

    f_stat, p_val = stats.f_oneway(*grouped)
    reject = bool(p_val < alpha)

    # Compute Eta-squared effect size & ANOVA SS breakdown
    grand_mean = float(work[metric_col].mean())
    ss_between = sum(len(g) * (float(np.mean(g)) - grand_mean) ** 2 for g in grouped)
    ss_within = sum(float(np.sum((g - np.mean(g)) ** 2)) for g in grouped)
    ss_total = ss_between + ss_within
    eta_sq = (ss_between / ss_total) if ss_total > 0 else 0.0
    k = len(grouped)
    df_between = k - 1
    df_within = n - k

    # Levene's homogeneity of variance
    lev_stat, lev_p = stats.levene(*grouped)
    lev_check = {
        "check": "Homogeneity of Variance (Levene)",
        "test": "Levene",
        "statistic": safe_float(lev_stat, 4),
        "p_value": safe_float(lev_p, 6),
        "passed": bool(lev_p >= 0.05),
        "note": "Group variances are comparable." if lev_p >= 0.05 else "Unequal variances detected across groups; verify with Kruskal-Wallis.",
    }
    kw_stat, kw_p = stats.kruskal(*grouped)

    # Tukey HSD post-hoc if significant and >= 3 groups
    posthoc_pairs: list[str] = []
    if reject and k >= 3:
        try:
            from statsmodels.stats.multicomp import pairwise_tukeyhsd

            tk = pairwise_tukeyhsd(endog=work[metric_col].to_numpy(), groups=work[group_col].astype(str).to_numpy(), alpha=alpha)
            for row in tk.summary().data[1:]:
                if row[6]:  # reject == True
                    posthoc_pairs.append(f"{row[0]} vs {row[1]} (diff={float(row[2]):+,.2f}, p-adj={float(row[3]):.4f})")
        except Exception:
            pass

    fig = go.Figure()
    for lbl, vals in zip(labels, grouped):
        fig.add_trace(go.Box(y=vals.tolist(), name=f"{lbl} (n={len(vals):,})", boxmean="sd"))
    plotly_fig = _apply_layout(fig, f"One-Way ANOVA: {metric_col} by {group_col} (F={f_stat:.2f}, p={p_val:.4e})", x_title=group_col, y_title=metric_col)

    summary_rows = [
        [lbl, f"{len(vals):,}", fmt_num(np.mean(vals), 2), fmt_num(np.median(vals), 2), fmt_num(np.std(vals, ddof=1), 2)]
        for lbl, vals in zip(labels, grouped)
    ]

    return {
        "method_info": StatisticalMethodInfo(
            category="statistical_inference",
            method_name="One-Way ANOVA (with Tukey HSD & Kruskal-Wallis Check)",
            formula="F = MS_between / MS_within = [SS_between / (k-1)] / [SS_within / (N-k)]",
            assumptions=[
                "Independent observations across and within groups.",
                "Approximate normality within each group.",
                "Homogeneity of variances (Levene's test).",
            ],
            assumption_checks=[lev_check],
        ),
        "calculation": CalculationDetails(
            sample_size=n,
            total_rows_in_dataset=len(df),
            missing_excluded=missing_excluded,
            formula_substituted=(
                f"F = ({ss_between:,.2f}/{df_between}) / ({ss_within:,.2f}/{df_within}) = {f_stat:.4f} (p = {p_val:.4e})"
            ),
            steps=[
                f"H₀: All {k} group means of '{metric_col}' are equal  vs  H₁: At least one group mean differs (α={alpha}).",
                f"SS_between = {ss_between:,.2f} (df={df_between}), SS_within = {ss_within:,.2f} (df={df_within}).",
                f"F = {f_stat:.4f}, p-value = {p_val:.4e}, Effect size η² = {eta_sq:.4f}.",
                f"Kruskal-Wallis robustness test: H = {kw_stat:.3f}, p = {kw_p:.4e}.",
            ]
            + ([f"Tukey HSD significant pairs: {'; '.join(posthoc_pairs[:5])}"] if posthoc_pairs else []),
            raw_metrics={"f_stat": safe_float(f_stat, 4), "p_value": safe_float(p_val, 8), "eta_squared": safe_float(eta_sq, 4), "kruskal_p": safe_float(kw_p, 8), "posthoc_pairs": posthoc_pairs, "reject_h0": reject},
        ),
        "result": ResultSummary(
            headline_value=f"F({df_between}, {df_within}) = {f_stat:.4f}, p = {'< 0.0001' if p_val < 0.0001 else f'{p_val:.4f}'}",
            percentage=f"η² = {eta_sq * 100:.2f}% variance explained",
            key_metrics=[
                {"label": "F-statistic", "value": f"{f_stat:.4f}"},
                {"label": "p-value", "value": "< 0.0001" if p_val < 0.0001 else f"{p_val:.4f}"},
                {"label": "Eta-squared (η²)", "value": f"{eta_sq:.4f}"},
                {"label": "Groups (k)", "value": str(k)},
                {"label": "Kruskal-Wallis p", "value": "< 0.0001" if kw_p < 0.0001 else f"{kw_p:.4f}"},
            ],
            decision=(
                f"REJECT H₀: Mean {metric_col} differs significantly across {group_col}."
                if reject
                else f"FAIL TO REJECT H₀: No significant difference in mean {metric_col} across {group_col}."
            ),
            warnings=[] if lev_check["passed"] else [lev_check["note"]],
        ),
        "visualization": VisualizationPayload(
            chart_type="boxplot",
            title=f"{metric_col} Across {group_col}",
            plotly_figure=plotly_fig,
            table={"headers": [group_col, "n", "Mean", "Median", "Std Dev"], "rows": summary_rows},
        ),
        "facts": {"kind": "anova", "group_col": group_col, "metric_col": metric_col, "k": k, "f_stat": safe_float(f_stat, 4), "p_value": safe_float(p_val, 8), "eta_squared": safe_float(eta_sq, 4), "posthoc_pairs": posthoc_pairs, "reject_h0": reject, "alpha": alpha, "n": n},
        "limitations": [] if lev_check["passed"] else [lev_check["note"]],
    }


def _confidence_interval(df: pd.DataFrame, plan: AnalysisPlan, alpha: float) -> dict[str, Any]:
    col = plan.params.get("column") or (plan.required_columns[0] if plan.required_columns else None)
    if not col or col not in df.columns:
        return _make_limitation_bundle("Specify a numeric or binary column for confidence interval estimation.", [], len(df))
    clean = pd.to_numeric(df[col], errors="coerce").dropna()
    n = len(clean)
    if n < 2:
        return _make_limitation_bundle(f"Need at least 2 valid values in '{col}'.", [], len(df))
    mean_val = float(clean.mean())
    std_val = float(clean.std(ddof=1))
    se = std_val / np.sqrt(n)
    t_crit = stats.t.ppf(1 - alpha / 2, df=n - 1)
    moe = t_crit * se
    lo, hi = mean_val - moe, mean_val + moe
    conf_pct = int(round((1 - alpha) * 100))

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=[mean_val],
            y=[col],
            error_x=dict(type="data", array=[moe], visible=True, color=_COLORS["primary"], thickness=3),
            mode="markers",
            marker=dict(size=14, color=_COLORS["primary"]),
            name=f"{conf_pct}% CI",
        )
    )
    plotly_fig = _apply_layout(fig, f"{conf_pct}% Confidence Interval for Mean of {col}", x_title=col, height=260)

    return {
        "method_info": StatisticalMethodInfo(
            category="statistical_inference",
            method_name=f"{conf_pct}% Student-t Confidence Interval for the Mean",
            formula="CI = x̄ ± t_(α/2, n-1) · (s / √n)",
            assumptions=["Independent random sample.", "Normality or sufficiently large n (≥30)."],
            assumption_checks=[check_normality(clean, col)],
        ),
        "calculation": CalculationDetails(
            sample_size=n,
            total_rows_in_dataset=len(df),
            missing_excluded=len(df) - n,
            formula_substituted=f"{mean_val:,.2f} ± {t_crit:.3f} × ({std_val:,.2f} / √{n:,}) = [{lo:,.2f}, {hi:,.2f}]",
            steps=[f"Mean = {mean_val:,.2f}, SD = {std_val:,.2f}, SE = {se:,.4f}, t_crit = {t_crit:.3f}.", f"Margin of error = ±{moe:,.2f}."],
            raw_metrics={"mean": safe_float(mean_val, 4), "ci_low": safe_float(lo, 4), "ci_high": safe_float(hi, 4), "moe": safe_float(moe, 4), "confidence": conf_pct},
        ),
        "result": ResultSummary(
            headline_value=f"{conf_pct}% CI: [{fmt_num(lo, 2)}, {fmt_num(hi, 2)}]",
            key_metrics=[{"label": "Sample Mean", "value": fmt_num(mean_val, 2)}, {"label": "Lower Bound", "value": fmt_num(lo, 2)}, {"label": "Upper Bound", "value": fmt_num(hi, 2)}, {"label": "Margin of Error", "value": f"±{fmt_num(moe, 2)}"}],
        ),
        "visualization": VisualizationPayload(chart_type="errorbar", title=f"{conf_pct}% CI for {col}", plotly_figure=plotly_fig),
        "facts": {"kind": "confidence_interval", "column": col, "mean": safe_float(mean_val, 2), "ci_low": safe_float(lo, 2), "ci_high": safe_float(hi, 2), "conf_pct": conf_pct, "n": n},
        "limitations": check_sample_size_warning(n),
    }


def _regression_analysis(df: pd.DataFrame, plan: AnalysisPlan, alpha: float) -> dict[str, Any]:
    import statsmodels.api as sm
    from sklearn.metrics import mean_absolute_error, mean_squared_error

    target = plan.params.get("target_col")
    features = [f for f in plan.params.get("feature_cols", []) if f in df.columns and f != target]
    if not target or target not in df.columns:
        return _make_limitation_bundle("Could not identify target variable for regression.", [], len(df))

    if not features:
        features = [c for c in df.select_dtypes(include=[np.number]).columns if c != target and df[c].nunique() > 2][:6]
    if not features:
        return _make_limitation_bundle("No numeric predictor features found for regression.", [], len(df))

    work = df[features + [target]].apply(pd.to_numeric, errors="coerce").dropna()
    n = len(work)
    if n < len(features) + 5:
        return _make_limitation_bundle(f"Insufficient complete rows (n={n}) for OLS regression.", [], len(df))

    X = sm.add_constant(work[features])
    y = work[target]
    model = sm.OLS(y, X).fit()
    preds = model.predict(X)
    rmse = float(np.sqrt(mean_squared_error(y, preds)))
    mae = float(mean_absolute_error(y, preds))

    coef_rows = []
    for name in model.params.index:
        coef_rows.append(
            [
                name,
                fmt_num(model.params[name], 4),
                fmt_num(model.bse[name], 4),
                fmt_num(model.tvalues[name], 3),
                "< 0.0001" if model.pvalues[name] < 0.0001 else f"{model.pvalues[name]:.4f}",
                "Yes" if model.pvalues[name] < alpha else "No",
            ]
        )

    fig = go.Figure()
    if len(features) == 1:
        fx = features[0]
        fig.add_trace(go.Scatter(x=work[fx].tolist(), y=y.tolist(), mode="markers", name="Actual", marker=dict(color=_COLORS["primary"], opacity=0.45)))
        order = np.argsort(work[fx].to_numpy())
        fig.add_trace(go.Scatter(x=work[fx].to_numpy()[order].tolist(), y=preds.to_numpy()[order].tolist(), mode="lines", name="OLS Fit", line=dict(color=_COLORS["danger"], width=2.5)))
        plotly_fig = _apply_layout(fig, f"Linear Regression: {target} ~ {fx} (R² = {model.rsquared:.3f})", x_title=fx, y_title=target)
    else:
        fig.add_trace(go.Scatter(x=y.tolist(), y=preds.tolist(), mode="markers", name="Predicted vs Actual", marker=dict(color=_COLORS["primary"], opacity=0.5)))
        mn, mx = float(min(y.min(), preds.min())), float(max(y.max(), preds.max()))
        fig.add_trace(go.Scatter(x=[mn, mx], y=[mn, mx], mode="lines", name="Ideal Fit (y=x)", line=dict(color=_COLORS["danger"], dash="dash")))
        plotly_fig = _apply_layout(fig, f"OLS Regression: Actual vs Predicted {target} (Adj. R² = {model.rsquared_adj:.3f})", x_title=f"Actual {target}", y_title=f"Predicted {target}")

    resid_norm = check_normality(pd.Series(model.resid), label="Residuals")
    return {
        "method_info": StatisticalMethodInfo(
            category="predictive_analytics",
            method_name="Ordinary Least Squares (OLS) Linear Regression",
            formula=f"{target} = β₀ + " + " + ".join([f"β{i+1}·{f}" for i, f in enumerate(features)]) + " + ε",
            probability_kind="not_applicable",
            assumptions=["Linear relationship.", "Independent homoscedastic errors.", "Normally distributed residuals.", "Low multicollinearity."],
            assumption_checks=[resid_norm],
        ),
        "calculation": CalculationDetails(
            sample_size=n,
            total_rows_in_dataset=len(df),
            missing_excluded=len(df) - n,
            formula_substituted=f"R² = {model.rsquared:.4f}, Adj. R² = {model.rsquared_adj:.4f}, F = {model.fvalue:.2f} (p = {model.f_pvalue:.4e})",
            steps=[f"Fitted OLS model predicting '{target}' using {len(features)} predictor(s) on n={n:,}.", f"RMSE = {rmse:,.2f}, MAE = {mae:,.2f}."],
            raw_metrics={"r2": safe_float(model.rsquared, 4), "adj_r2": safe_float(model.rsquared_adj, 4), "rmse": safe_float(rmse, 4), "mae": safe_float(mae, 4), "f_stat": safe_float(model.fvalue, 4), "f_pvalue": safe_float(model.f_pvalue, 8)},
        ),
        "result": ResultSummary(
            headline_value=f"R² = {model.rsquared:.4f} (Adj. R² = {model.rsquared_adj:.4f})",
            percentage=f"{model.rsquared * 100:.1f}% variance explained",
            key_metrics=[
                {"label": "R²", "value": f"{model.rsquared:.4f}"},
                {"label": "Adj. R²", "value": f"{model.rsquared_adj:.4f}"},
                {"label": "RMSE", "value": fmt_num(rmse, 2)},
                {"label": "MAE", "value": fmt_num(mae, 2)},
                {"label": "F-test p", "value": "< 0.0001" if model.f_pvalue < 0.0001 else f"{model.f_pvalue:.4f}"},
            ],
            decision=f"Model overall is {'statistically significant' if model.f_pvalue < alpha else 'not statistically significant'} (α={alpha}).",
            warnings=["Regression slopes capture statistical association, not causal intervention effects."],
        ),
        "visualization": VisualizationPayload(
            chart_type="scatter",
            title=f"Regression Fit: {target}",
            plotly_figure=plotly_fig,
            table={"headers": ["Term", "Coef (β)", "Std Err", "t-stat", "p-value", "Significant"], "rows": coef_rows},
        ),
        "facts": {"kind": "regression", "target": target, "features": features, "r2": safe_float(model.rsquared, 4), "adj_r2": safe_float(model.rsquared_adj, 4), "rmse": safe_float(rmse, 2), "f_pvalue": safe_float(model.f_pvalue, 8), "n": n},
        "limitations": ["Correlation/regression does not prove causation; check residual normality and omitted variable bias."],
    }


def _churn_prediction(df: pd.DataFrame, plan: AnalysisPlan, alpha: float, customer_features: dict[str, Any] | None = None) -> dict[str, Any]:
    """Train calibrated classification models (LogReg vs RandomForest), evaluate via CV, explain with SHAP."""
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    target_col = plan.params.get("target_col")
    if not target_col or target_col not in df.columns:
        for c in df.columns:
            if any(k in c.lower() for k in ("churn", "attrition", "default", "cancel", "stopped", "retained")):
                target_col = c
                break

    if not target_col or target_col not in df.columns:
        return _make_limitation_bundle(
            "Dataset does not contain a churn/classification target column.",
            [
                "To predict customer churn probability, upload a dataset containing a binary outcome column (e.g., 'Churned', 'Attrition', 'Cancelled').",
                f"Columns found: {', '.join(df.columns.tolist())}",
            ],
            len(df),
        )

    work = df.dropna(subset=[target_col]).copy()
    raw_y = work[target_col]
    # Convert target cleanly to binary 0/1
    if pd.api.types.is_numeric_dtype(raw_y):
        uniq_vals = sorted(raw_y.unique().tolist())
        if len(uniq_vals) != 2:
            return _make_limitation_bundle(f"Target column '{target_col}' must be binary (2 classes) for churn probability.", [f"Found {len(uniq_vals)} unique values."], len(df))
        y = (raw_y == max(uniq_vals)).astype(int).to_numpy()
    else:
        y_str = raw_y.astype(str).str.strip().str.lower()
        pos_tokens = {"yes", "true", "1", "churn", "churned", "attrition", "cancelled", "canceled", "left"}
        if y_str.isin(pos_tokens).any():
            y = y_str.isin(pos_tokens).astype(int).to_numpy()
        else:
            uniq_s = sorted(y_str.unique().tolist())
            if len(uniq_s) != 2:
                return _make_limitation_bundle(f"Target column '{target_col}' must have exactly 2 classes.", [], len(df))
            y = (y_str == uniq_s[1]).astype(int).to_numpy()

    n = len(work)
    if n < 30 or y.sum() < 5 or (n - y.sum()) < 5:
        return _make_limitation_bundle(
            f"Insufficient class counts in '{target_col}' (n={n}, positives={int(y.sum())}) to train a reliable classifier.",
            ["Need at least 30 rows with at least 5 observations in each class."],
            len(df),
        )

    # Exclude ID columns, date columns, and leakage columns from features
    drop_cols = {target_col}
    for c in work.columns:
        lc = c.lower()
        if any(k in lc for k in ("_id", "id$", "uuid", "name", "email")) and work[c].nunique() > 0.85 * n:
            drop_cols.add(c)
        if pd.api.types.is_datetime64_any_dtype(work[c]):
            drop_cols.add(c)
        elif work[c].dtype == object and any(k in lc for k in ("date", "timestamp")):
            drop_cols.add(c)

    feature_cols = [c for c in work.columns if c not in drop_cols]
    X = work[feature_cols].copy()
    num_feats = X.select_dtypes(include=[np.number]).columns.tolist()
    cat_feats = [c for c in feature_cols if c not in num_feats]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_feats),
            ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat_feats),
        ]
    )

    lr_pipe = Pipeline([("pre", preprocessor), ("clf", LogisticRegression(max_iter=1000, random_state=42))])
    rf_pipe = Pipeline([("pre", preprocessor), ("clf", RandomForestClassifier(n_estimators=160, max_depth=8, random_state=42, n_jobs=1))])

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    lr_auc = float(cross_val_score(lr_pipe, X, y, cv=cv, scoring="roc_auc").mean())
    rf_auc = float(cross_val_score(rf_pipe, X, y, cv=cv, scoring="roc_auc").mean())

    best_name, best_pipe, best_auc = ("Logistic Regression", lr_pipe, lr_auc) if lr_auc >= rf_auc else ("Random Forest", rf_pipe, rf_auc)

    # Fit on train/test split for unbiased held-out metrics, then full data for scoring & SHAP
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)
    best_pipe.fit(X_tr, y_tr)
    test_probs = best_pipe.predict_proba(X_te)[:, 1]
    from sklearn.metrics import brier_score_loss, roc_auc_score

    test_auc = float(roc_auc_score(y_te, test_probs))
    brier = float(brier_score_loss(y_te, test_probs))

    # Refit on full data for population scoring & SHAP
    best_pipe.fit(X, y)
    all_probs = best_pipe.predict_proba(X)[:, 1]
    actual_rate = float(y.mean())
    mean_pred_prob = float(all_probs.mean())
    high_risk_n = int((all_probs >= 0.65).sum())
    med_risk_n = int(((all_probs >= 0.35) & (all_probs < 0.65)).sum())
    low_risk_n = int((all_probs < 0.35).sum())

    # Optional individual customer scoring
    target_prob = mean_pred_prob
    scoring_label = "Portfolio Average Predicted Probability"
    if customer_features:
        row_dict = {}
        for col in feature_cols:
            if col in customer_features:
                row_dict[col] = customer_features[col]
            elif col in num_feats:
                row_dict[col] = float(X[col].median())
            else:
                row_dict[col] = X[col].mode().iloc[0] if len(X[col].mode()) else "Unknown"
        target_prob = float(best_pipe.predict_proba(pd.DataFrame([row_dict]))[0, 1])
        scoring_label = "Individual Customer Predicted Churn Probability"

    risk_cat = churn_risk_category(target_prob)

    # Extract SHAP feature importance (with safe fallback)
    pre_fitted = best_pipe.named_steps["pre"]
    clf_fitted = best_pipe.named_steps["clf"]
    transformed_X = pre_fitted.transform(X)
    raw_feat_names = pre_fitted.get_feature_names_out().tolist()
    clean_feat_names = [fn.replace("num__", "").replace("cat__", "") for fn in raw_feat_names]

    explain_method = "SHAP"
    try:
        import shap

        bg_idx = np.random.default_rng(42).choice(len(transformed_X), size=min(180, len(transformed_X)), replace=False)
        X_bg = transformed_X[bg_idx]
        if isinstance(clf_fitted, RandomForestClassifier):
            explainer = shap.TreeExplainer(clf_fitted)
            sv = explainer.shap_values(X_bg)
            if isinstance(sv, list):
                sv = sv[1]
            elif getattr(sv, "ndim", 2) == 3:
                sv = sv[:, :, 1]
        else:
            explainer = shap.LinearExplainer(clf_fitted, X_bg)
            sv = explainer.shap_values(X_bg)
        mean_abs_shap = np.abs(np.asarray(sv)).mean(axis=0)
    except Exception:
        explain_method = "Model Feature Importance"
        if hasattr(clf_fitted, "coef_"):
            mean_abs_shap = np.abs(clf_fitted.coef_[0])
        elif hasattr(clf_fitted, "feature_importances_"):
            mean_abs_shap = clf_fitted.feature_importances_
        else:
            mean_abs_shap = np.ones(len(clean_feat_names))

    top_idx = np.argsort(mean_abs_shap)[::-1][:10]
    top_names = [clean_feat_names[i] for i in top_idx][::-1]
    top_vals = [float(mean_abs_shap[i]) for i in top_idx][::-1]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            y=top_names,
            x=top_vals,
            orientation="h",
            marker_color=_COLORS["purple"],
            text=[f"{v:.3f}" for v in top_vals],
            textposition="auto",
        )
    )
    plotly_fig = _apply_layout(
        fig,
        f"Top Churn Drivers ({explain_method} — {best_name}, CV AUC={best_auc:.3f})",
        x_title=f"Mean |{explain_method} Impact|",
        y_title="Feature",
        height=390,
    )

    top_drivers_display = [(clean_feat_names[i], round(float(mean_abs_shap[i]), 4)) for i in np.argsort(mean_abs_shap)[::-1][:5]]

    return {
        "method_info": StatisticalMethodInfo(
            category="predictive_analytics",
            method_name=f"Supervised Classification ({best_name}) + {explain_method} Explainability",
            formula="P(Churn=1 | X) = σ(β₀ + βᵀX)  [selected best 5-fold CV ROC-AUC vs Random Forest]",
            probability_kind="ml_predicted",
            assumptions=[
                "IMPORTANT: Predicted churn probability is an ML MODEL ESTIMATE, distinct from historical actual churn rate.",
                f"Historical actual rate in dataset = {fmt_pct(actual_rate)} vs model mean predicted probability = {fmt_pct(mean_pred_prob)}.",
                "Assumes future customer behavior mirrors patterns in the training data.",
            ],
            assumption_checks=[
                {
                    "check": "5-Fold CV ROC-AUC (Model Discrimination)",
                    "test": f"{best_name} vs alternate",
                    "statistic": safe_float(best_auc, 3),
                    "p_value": None,
                    "passed": bool(best_auc >= 0.70),
                    "note": f"LogReg CV AUC = {lr_auc:.3f} | RF CV AUC = {rf_auc:.3f} | Held-out Test AUC = {test_auc:.3f} | Brier = {brier:.3f}.",
                }
            ],
        ),
        "calculation": CalculationDetails(
            sample_size=n,
            total_rows_in_dataset=len(df),
            missing_excluded=len(df) - n,
            unit_of_analysis="customer/row",
            formula_substituted=(
                f"Trained {len(feature_cols)} features ({len(num_feats)} numeric, {len(cat_feats)} categorical) → "
                f"{best_name} selected (5-fold CV AUC={best_auc:.3f}, Test AUC={test_auc:.3f})."
            ),
            steps=[
                f"Actual historical '{target_col}' rate: {int(y.sum()):,} / {n:,} = {fmt_pct(actual_rate)}.",
                f"5-fold stratified CV comparison: Logistic Regression AUC = {lr_auc:.3f}, Random Forest AUC = {rf_auc:.3f}.",
                f"Selected {best_name} (Test AUC = {test_auc:.3f}, Brier calibration score = {brier:.3f}).",
                f"{scoring_label}: {fmt_pct(target_prob)} → Risk Category: {risk_cat}.",
                f"Portfolio Risk Segmentation: High (≥65%) = {high_risk_n:,}, Medium (35–64%) = {med_risk_n:,}, Low (<35%) = {low_risk_n:,}.",
                f"Top {explain_method} drivers: " + ", ".join([f"{nm} ({vl:.3f})" for nm, vl in top_drivers_display]),
            ],
            raw_metrics={
                "target_col": target_col,
                "best_model": best_name,
                "lr_auc": safe_float(lr_auc, 4),
                "rf_auc": safe_float(rf_auc, 4),
                "test_auc": safe_float(test_auc, 4),
                "brier_score": safe_float(brier, 4),
                "actual_rate": safe_float(actual_rate, 6),
                "predicted_prob": safe_float(target_prob, 6),
                "risk_category": risk_cat,
                "high_risk_count": high_risk_n,
                "med_risk_count": med_risk_n,
                "low_risk_count": low_risk_n,
                "top_drivers": top_drivers_display,
                "explain_method": explain_method,
            },
        ),
        "result": ResultSummary(
            headline_value=f"Predicted Churn: {fmt_pct(target_prob)} ({risk_cat})",
            percentage=fmt_pct(target_prob),
            risk_category=risk_cat,
            key_metrics=[
                {"label": "Predicted Churn Prob", "value": fmt_pct(target_prob)},
                {"label": "Actual Historical Rate", "value": fmt_pct(actual_rate)},
                {"label": "Risk Category", "value": risk_cat},
                {"label": "Best Model", "value": best_name},
                {"label": "CV ROC-AUC", "value": f"{best_auc:.3f}"},
                {"label": "High-Risk Customers", "value": f"{high_risk_n:,} ({high_risk_n/n*100:.1f}%)"},
            ],
            decision=f"{risk_cat} — {high_risk_n:,} records ({high_risk_n/n*100:.1f}%) have predicted churn probability ≥ 65%.",
            validation_notes=[f"Brier score = {brier:.3f} (lower is better calibrated; 0 is perfect)."],
            warnings=["ML predicted probabilities estimate likelihood conditional on historical features; validate before automated retention spend."],
        ),
        "visualization": VisualizationPayload(
            chart_type="horizontal_bar",
            title=f"{explain_method} Feature Importance",
            plotly_figure=plotly_fig,
            table={
                "headers": ["Risk Segment", "Threshold", "Customers", "Share (%)"],
                "rows": [
                    ["High Risk", "≥ 65%", f"{high_risk_n:,}", f"{high_risk_n/n*100:.1f}%"],
                    ["Medium Risk", "35% – 64.9%", f"{med_risk_n:,}", f"{med_risk_n/n*100:.1f}%"],
                    ["Low Risk", "< 35%", f"{low_risk_n:,}", f"{low_risk_n/n*100:.1f}%"],
                ],
            },
        ),
        "facts": {
            "kind": "churn_prediction",
            "target_col": target_col,
            "best_model": best_name,
            "cv_auc": safe_float(best_auc, 3),
            "test_auc": safe_float(test_auc, 3),
            "actual_rate": fmt_pct(actual_rate),
            "predicted_prob": fmt_pct(target_prob),
            "risk_category": risk_cat,
            "high_risk_count": high_risk_n,
            "high_risk_pct": f"{high_risk_n/n*100:.1f}%",
            "top_drivers": top_drivers_display,
            "explain_method": explain_method,
            "n": n,
        },
        "limitations": ["Predicted probability is ML-estimated (not guaranteed future outcome) and reflects historical patterns in the uploaded dataset."],
    }


def _sales_forecasting(df: pd.DataFrame, plan: AnalysisPlan, alpha: float) -> dict[str, Any]:
    date_col = plan.params.get("date_col")
    metric_col = plan.params.get("metric_col")
    horizon = int(plan.params.get("horizon", 6))
    horizon = max(1, min(horizon, 24))

    if not date_col or date_col not in df.columns:
        return _make_limitation_bundle("Forecasting requires a datetime/date column in the dataset.", [], len(df))
    if not metric_col or metric_col not in df.columns:
        return _make_limitation_bundle("Forecasting requires a numeric metric column (e.g., Sales).", [], len(df))

    work = df[[date_col, metric_col]].copy()
    work[date_col] = pd.to_datetime(work[date_col], errors="coerce")
    work[metric_col] = pd.to_numeric(work[metric_col], errors="coerce")
    work = work.dropna()
    if len(work) < 6:
        return _make_limitation_bundle("Insufficient timestamped records for trend/forecast analysis.", [], len(df))

    ts = work.set_index(date_col)[metric_col].resample("MS").sum()
    ts = ts[ts.index.notna()]
    m = len(ts)
    if m < 4:
        return _make_limitation_bundle(f"Need at least 4 monthly periods to forecast; found only {m}.", [], len(df))

    # Trend significance via OLS slope
    t_idx = np.arange(m, dtype=float)
    slope, intercept, r_val, p_trend, std_err = stats.linregress(t_idx, ts.to_numpy())
    future_idx = np.arange(m, m + horizon, dtype=float)
    future_dates = pd.date_range(start=ts.index[-1] + pd.offsets.MonthBegin(1), periods=horizon, freq="MS")

    # Fit Exponential Smoothing when enough data, else linear trend
    model_used = "Linear Trend Projection"
    try:
        from statsmodels.tsa.holtwinters import ExponentialSmoothing

        if m >= 18:
            fit = ExponentialSmoothing(ts, trend="add", seasonal="add", seasonal_periods=12, damped_trend=True).fit()
            forecast = fit.forecast(horizon).to_numpy()
            resid = (ts - fit.fittedvalues).to_numpy()
            model_used = "Holt-Winters Exponential Smoothing (Damped + Seasonal)"
        elif m >= 8:
            fit = ExponentialSmoothing(ts, trend="add", damped_trend=True).fit()
            forecast = fit.forecast(horizon).to_numpy()
            resid = (ts - fit.fittedvalues).to_numpy()
            model_used = "Holt's Damped Linear Exponential Smoothing"
        else:
            forecast = intercept + slope * future_idx
            resid = ts.to_numpy() - (intercept + slope * t_idx)
    except Exception:
        forecast = intercept + slope * future_idx
        resid = ts.to_numpy() - (intercept + slope * t_idx)

    resid_std = float(np.std(resid, ddof=1)) if len(resid) > 2 else float(ts.std())
    z95 = stats.norm.ppf(1 - alpha / 2)
    step_scale = np.sqrt(np.arange(1, horizon + 1))
    upper = forecast + z95 * resid_std * step_scale
    lower = np.maximum(0.0, forecast - z95 * resid_std * step_scale)
    forecast_total = float(forecast.sum())

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=ts.index.strftime("%Y-%m").tolist(), y=ts.values.tolist(), mode="lines+markers", name="Historical Monthly", line=dict(color=_COLORS["primary"], width=2.5)))
    fig.add_trace(go.Scatter(x=future_dates.strftime("%Y-%m").tolist(), y=forecast.tolist(), mode="lines+markers", name="Forecast", line=dict(color=_COLORS["accent"], width=2.5, dash="dash")))
    fig.add_trace(go.Scatter(
        x=future_dates.strftime("%Y-%m").tolist() + future_dates.strftime("%Y-%m").tolist()[::-1],
        y=upper.tolist() + lower.tolist()[::-1],
        fill="toself",
        fillcolor="rgba(217,119,6,0.16)",
        line=dict(color="rgba(255,255,255,0)"),
        name="95% Prediction Interval",
    ))
    plotly_fig = _apply_layout(fig, f"{metric_col} Monthly Trend & {horizon}-Month Forecast", x_title="Month", y_title=metric_col)

    trend_dir = "upward" if slope > 0 else "downward"
    rows = [[d.strftime("%Y-%m"), fmt_num(f, 2), fmt_num(lo, 2), fmt_num(hi, 2)] for d, f, lo, hi in zip(future_dates, forecast, lower, upper)]

    return {
        "method_info": StatisticalMethodInfo(
            category="predictive_analytics",
            method_name=model_used,
            formula="ŷ_(t+h) = Level + h·Trend (+ Seasonality) ;  PI₉₅ = ŷ ± 1.96·σ_resid·√h",
            probability_kind="not_applicable",
            assumptions=["Future demand continues recent trend/seasonality patterns.", "No sudden external shocks or structural breaks."],
        ),
        "calculation": CalculationDetails(
            sample_size=len(work),
            total_rows_in_dataset=len(df),
            missing_excluded=len(df) - len(work),
            unit_of_analysis=f"{m} monthly periods",
            formula_substituted=f"Linear trend slope = {slope:+,.2f}/month (R² = {r_val**2:.3f}, p = {p_trend:.4e}) ;  {horizon}-mo forecast sum = {forecast_total:,.2f}",
            steps=[
                f"Aggregated {len(work):,} records into {m} monthly totals.",
                f"Trend test: {trend_dir} slope of {slope:+,.2f}/month (p = {p_trend:.4e}).",
                f"Residual SD = {resid_std:,.2f}; computed 95% expanding prediction intervals.",
            ],
            raw_metrics={"slope_per_month": safe_float(slope, 2), "trend_p": safe_float(p_trend, 6), "forecast_total": safe_float(forecast_total, 2), "horizon": horizon, "model": model_used},
        ),
        "result": ResultSummary(
            headline_value=f"Next {horizon} Mo Forecast: {fmt_num(forecast_total, 2)}",
            key_metrics=[
                {"label": "Monthly Trend", "value": f"{slope:+,.2f}/mo"},
                {"label": "Trend p-value", "value": "< 0.0001" if p_trend < 0.0001 else f"{p_trend:.4f}"},
                {"label": f"Next Mo ({future_dates[0].strftime('%Y-%m')})", "value": fmt_num(forecast[0], 2)},
                {"label": f"{horizon}-Mo Total", "value": fmt_num(forecast_total, 2)},
                {"label": "Periods Used", "value": f"{m} months"},
            ],
            decision=f"Statistically significant {trend_dir} trend (p={p_trend:.4f})." if p_trend < alpha else f"No statistically significant linear trend (p={p_trend:.4f}).",
        ),
        "visualization": VisualizationPayload(
            chart_type="line_forecast",
            title=f"{metric_col} Forecast",
            plotly_figure=plotly_fig,
            table={"headers": ["Month", "Forecast", "95% Lower", "95% Upper"], "rows": rows},
        ),
        "facts": {"kind": "sales_forecasting", "metric_col": metric_col, "slope": safe_float(slope, 2), "trend_dir": trend_dir, "trend_p": safe_float(p_trend, 6), "forecast_total": safe_float(forecast_total, 2), "horizon": horizon, "model": model_used, "periods": m},
        "limitations": ["Forecast intervals widen with horizon and assume historical trend/seasonality continue unchanged."],
    }


def execute_plan(
    df: pd.DataFrame,
    plan: AnalysisPlan,
    alpha: float = 0.05,
    customer_features: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Dispatch an AnalysisPlan to the exact Python statistical calculation."""
    dispatch = {
        "descriptive_summary": _describe_series,
        "correlation": _correlation_analysis,
        "correlation_matrix": _correlation_matrix,
        "basic_probability": _basic_probability,
        "conditional_probability": _conditional_probability,
        "bayes_theorem": _bayes_theorem,
        "expected_value": _expected_value,
        "probability_distribution": _probability_distribution,
        "hypothesis_t_test": _hypothesis_t_test,
        "hypothesis_z_test": _hypothesis_z_test,
        "chi_square_test": _chi_square_test,
        "anova_test": _anova_test,
        "confidence_interval": _confidence_interval,
        "regression_analysis": _regression_analysis,
        "sales_forecasting": _sales_forecasting,
    }
    if plan.method == "churn_prediction":
        return _churn_prediction(df, plan, alpha, customer_features=customer_features)
    if plan.method in ("time_ranking", "group_ranking", "aggregation_query", "business_advisory"):
        from .qa_handlers import (
            handle_aggregation_query,
            handle_business_advisory,
            handle_group_ranking,
            handle_time_ranking,
        )

        qa_map = {
            "time_ranking": handle_time_ranking,
            "group_ranking": handle_group_ranking,
            "aggregation_query": handle_aggregation_query,
            "business_advisory": handle_business_advisory,
        }
        return qa_map[plan.method](df, plan, alpha)
    if plan.method == "data_limitation":
        return _make_limitation_bundle(
            plan.params.get("reason", "The question cannot be answered accurately with the uploaded dataset."),
            plan.params.get("details", []),
            len(df),
        )
    handler = dispatch.get(plan.method)
    if not handler:
        return _make_limitation_bundle(
            f"Unsupported statistical method '{plan.method}'.",
            ["Try rephrasing your question as a descriptive, probability, hypothesis test, or prediction question."],
            len(df),
        )
    return handler(df, plan, alpha)
