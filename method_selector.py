"""Intelligent statistical method selector (OpenAI GPT + deterministic NLP fallback)."""

from __future__ import annotations

import json
import re
from typing import Any

import pandas as pd

from .config import config
from .data_manager import data_manager
from .models import AnalysisPlan

SUPPORTED_METHODS = [
    "descriptive_summary",
    "correlation",
    "correlation_matrix",
    "basic_probability",
    "conditional_probability",
    "bayes_theorem",
    "expected_value",
    "probability_distribution",
    "hypothesis_t_test",
    "hypothesis_z_test",
    "chi_square_test",
    "anova_test",
    "confidence_interval",
    "regression_analysis",
    "churn_prediction",
    "sales_forecasting",
    "time_ranking",
    "group_ranking",
    "aggregation_query",
    "business_advisory",
    "data_limitation",
]


def _normalize_text(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def _find_mentioned_columns(q_norm: str, df: pd.DataFrame) -> list[str]:
    """Return columns mentioned in the question, ordered by position of appearance."""
    hits: list[tuple[int, int, str]] = []
    q_padded = f" {q_norm} "
    for col in df.columns:
        c_norm = _normalize_text(col)
        if not c_norm:
            continue
        idx = q_padded.find(f" {c_norm} ")
        if idx != -1:
            hits.append((idx, -len(c_norm), col))
            continue
        # Match singular/plural or token stem (e.g., "discounts" -> "Discount")
        tokens = [t for t in c_norm.split() if len(t) >= 3]
        for tok in tokens:
            stem = tok.rstrip("s") if len(tok) > 4 else tok
            m = re.search(rf"\b{re.escape(stem)}\w*\b", q_norm)
            if m and tok not in ("customer", "product", "order", "value", "type", "group", "rate", "applied", "method", "channel", "month", "months", "year", "years", "quarter", "day", "days"):
                hits.append((m.start(), -len(tok), col))
                break
    # Deduplicate keeping earliest hit
    hits.sort()
    seen: set[str] = set()
    ordered: list[str] = []
    for _, _, col in hits:
        if col not in seen:
            seen.add(col)
            ordered.append(col)
    return ordered


def _find_mentioned_category_values(q_norm: str, df: pd.DataFrame) -> list[tuple[int, str, str]]:
    """Find (position, column, actual_value) pairs for categorical/boolean values mentioned in query."""
    hits: list[tuple[int, str, str]] = []
    for col in df.columns:
        if df[col].dtype == object or str(df[col].dtype) in ("category", "string", "bool"):
            uniq = df[col].dropna().astype(str).unique().tolist()
            if len(uniq) > 40:
                continue
            for val in uniq:
                v_norm = _normalize_text(val)
                if len(v_norm) < 2:
                    continue
                # Match exact phrase or singular/stem (e.g., "electronic" -> "Electronics")
                stem = v_norm.rstrip("s") if len(v_norm) > 4 and " " not in v_norm else v_norm
                m = re.search(rf"\b{re.escape(stem)}\w*\b", q_norm)
                if m:
                    # Skip super generic words like "no" / "yes" unless explicit
                    if v_norm in ("yes", "no") and f" {v_norm} " not in f" {q_norm} ":
                        continue
                    if v_norm in ("no", "yes") and len(uniq) == 2:
                        continue
                    hits.append((m.start(), col, val))
    hits.sort(key=lambda x: x[0])
    # Deduplicate per (col, val)
    seen: set[tuple[str, str]] = set()
    result: list[tuple[int, str, str]] = []
    for pos, col, val in hits:
        if (col, val) not in seen:
            seen.add((col, val))
            result.append((pos, col, val))
    return result


def _pick_numeric_col(df: pd.DataFrame, candidates: list[str], preferred_keywords: tuple[str, ...]) -> str | None:
    num_cols = set(df.select_dtypes(include=["number"]).columns.tolist())
    # First check mentioned numeric columns
    for c in candidates:
        if c in num_cols:
            return c
    # Then check keyword match
    for kw in preferred_keywords:
        for c in num_cols:
            if kw in c.lower():
                return c
    return next(iter(num_cols), None)


def _pick_group_col(df: pd.DataFrame, candidates: list[str], preferred_keywords: tuple[str, ...]) -> str | None:
    low_card = [c for c in df.columns if 2 <= df[c].nunique(dropna=True) <= 20]
    for c in candidates:
        if c in low_card:
            return c
    for kw in preferred_keywords:
        for c in low_card:
            if kw in c.lower():
                return c
    return low_card[0] if low_card else None


def _plan_with_rules(question: str, df: pd.DataFrame) -> AnalysisPlan:
    q_norm = _normalize_text(question)
    mentioned_cols = _find_mentioned_columns(q_norm, df)
    mentioned_vals = _find_mentioned_category_values(q_norm, df)
    num_cols = df.select_dtypes(include=["number"]).columns.tolist()
    dt_cols = [c for c in df.columns if pd.api.types.is_datetime64_any_dtype(df[c]) or "date" in c.lower()]
    churn_cols = [c for c in df.columns if any(k in c.lower() for k in ("churn", "attrition", "cancel", "default", "retained"))]

    # 0. Open-ended business strategy / advisory ("what kind of offer...", "how to increase sales", "insights", "recommendations")
    if any(
        k in q_norm
        for k in (
            "what kind of offer",
            "what offer",
            "which offer",
            "suggest offer",
            "promo strategy",
            "promotion strategy",
            "how can we increase",
            "how to increase",
            "how can i increase",
            "how to improve",
            "how can we improve",
            "what should we do",
            "what strategy",
            "good profit",
            "improve profit",
            "boost sales",
            "business recommendation",
            "key insights",
            "main insights",
            "give me insights",
            "what insights",
            "actionable insights",
            "summarize the dataset",
            "summarize this dataset",
            "overview of the dataset",
        )
    ):
        return AnalysisPlan(
            category="business_advisory",
            method="business_advisory",
            intent_summary="Run multi-dimensional opportunity & strategy analysis grounded in the uploaded dataset.",
            required_columns=mentioned_cols[:4],
            params={},
            planner_source="rule_engine",
            confidence=0.92,
        )

    # 0b. Time-based ranking ("which month had highest sale", "which month has higher discount", "lowest revenue month", "best quarter")
    time_granularity = None
    if any(k in q_norm for k in ("which month", "what month", "best month", "worst month", "peak month", "slowest month", "highest month", "lowest month", "month had", "month has", "month with")):
        time_granularity = "month"
    elif any(k in q_norm for k in ("which year", "what year", "best year", "worst year", "year had", "year has")):
        time_granularity = "year"
    elif any(k in q_norm for k in ("which quarter", "what quarter", "best quarter", "worst quarter")):
        time_granularity = "quarter"
    elif any(k in q_norm for k in ("which day", "what day", "weekday", "day of week", "busiest day")):
        time_granularity = "weekday"

    if time_granularity is not None:
        direction = "min" if any(k in q_norm for k in ("lowest", "least", "worst", "minimum", "smallest", "slowest", "bottom", "lower")) else "max"
        agg = "mean" if any(k in q_norm for k in ("average", "avg", "mean")) else ("max" if "single max" in q_norm else "auto")
        # Detect metric cleanly (handles "sale"/"sales", "discount", "profit", etc., excluding time-word columns like Tenure_Months)
        non_time_nums = [c for c in mentioned_cols if c in num_cols and not any(t in c.lower() for t in ("tenure", "month", "year", "quarter", "day_"))]
        metric_candidates = non_time_nums
        if not metric_candidates:
            if "discount" in q_norm:
                metric_candidates = [c for c in num_cols if "discount" in c.lower()]
            elif "profit" in q_norm or "margin" in q_norm:
                metric_candidates = [c for c in num_cols if any(x in c.lower() for x in ("profit", "margin"))]
            elif "sale" in q_norm or "revenue" in q_norm:
                metric_candidates = [c for c in num_cols if any(x in c.lower() for x in ("sale", "revenue", "amount", "spend", "total"))]
            elif "quantity" in q_norm or "unit" in q_norm or "orders" in q_norm:
                metric_candidates = [c for c in num_cols if any(x in c.lower() for x in ("quantity", "qty", "unit", "order"))]
        metric = _pick_numeric_col(df, metric_candidates, ("sales", "revenue", "discount", "profit", "amount"))
        return AnalysisPlan(
            category="exploratory_qa",
            method="time_ranking",
            intent_summary=f"Find which {time_granularity} had the {'lowest' if direction == 'min' else 'highest'} {metric or 'value'}.",
            required_columns=[metric] if metric else [],
            params={"metric_col": metric, "granularity": time_granularity, "direction": direction, "agg": agg},
            planner_source="rule_engine",
            confidence=0.95,
        )

    # 1. Churn / Stop purchasing / Classification Probability
    if any(k in q_norm for k in ("churn", "stop purchasing", "stop buying", "attrition", "leave our company", "cancel", "risk category", "predicted probability", "risk of losing")):
        if churn_cols:
            return AnalysisPlan(
                category="predictive_analytics",
                method="churn_prediction",
                intent_summary="Predict customer churn probability using supervised classification and SHAP explainability.",
                required_columns=[churn_cols[0]],
                params={"target_col": churn_cols[0]},
                planner_source="rule_engine",
                confidence=0.95,
            )
        return AnalysisPlan(
            category="data_limitation",
            method="data_limitation",
            intent_summary="Churn prediction requested but no churn/target column exists.",
            params={
                "reason": "The uploaded dataset does not contain a customer churn / retention outcome column.",
                "details": [
                    "A supervised classification model requires a historical binary outcome column (e.g., 'Churned', 'Attrition', 'Cancelled').",
                    f"Available columns: {', '.join(df.columns.tolist())}",
                ],
            },
            planner_source="rule_engine",
            confidence=0.90,
        )

    # 2. Sales Forecasting / Future Trend
    if any(k in q_norm for k in ("forecast", "next month", "next quarter", "next 6", "next 3", "future sales", "predict sales", "time series", "trend over time", "sales trend")):
        date_col = dt_cols[0] if dt_cols else None
        metric = _pick_numeric_col(df, mentioned_cols, ("sales", "revenue", "amount", "profit", "quantity"))
        m_horizon = re.search(r"next\s+(\d+)\s+month", q_norm)
        horizon = int(m_horizon.group(1)) if m_horizon else (3 if "quarter" in q_norm else 6)
        if date_col and metric:
            return AnalysisPlan(
                category="predictive_analytics",
                method="sales_forecasting",
                intent_summary=f"Forecast {metric} for the next {horizon} months using time-series modeling.",
                required_columns=[date_col, metric],
                params={"date_col": date_col, "metric_col": metric, "horizon": horizon},
                planner_source="rule_engine",
                confidence=0.92,
            )
        return AnalysisPlan(
            category="data_limitation",
            method="data_limitation",
            intent_summary="Forecasting requested without required date/metric column.",
            params={"reason": "Sales forecasting requires both a date/time column and a numeric measure column."},
            planner_source="rule_engine",
        )

    # 3. Bayes' Theorem
    if "bayes" in q_norm or "posterior" in q_norm or "prior probability" in q_norm:
        if len(mentioned_vals) >= 2:
            _, ev_col, ev_val = mentioned_vals[0]
            _, cd_col, cd_val = mentioned_vals[1]
            return AnalysisPlan(
                category="probability_analysis",
                method="bayes_theorem",
                intent_summary=f"Apply Bayes' theorem for P({ev_val} | {cd_val}).",
                required_columns=[ev_col, cd_col],
                params={"event_col": ev_col, "event_val": ev_val, "cond_col": cd_col, "cond_val": cd_val},
                planner_source="rule_engine",
                confidence=0.90,
            )

    # 4. Conditional Probability ("given", "if they belong", "assuming", "among", "conditional")
    if any(k in q_norm for k in ("given", "conditional", "if they are", "if they belong", "if the customer", "knowing that")) or (
        "probability" in q_norm and len(mentioned_vals) >= 2
    ):
        if len(mentioned_vals) >= 2:
            # Respect phrasing: "P(A given B)" -> first value is A, second is B
            _, ev_col, ev_val = mentioned_vals[0]
            _, cd_col, cd_val = mentioned_vals[1]
            if ev_col != cd_col:
                return AnalysisPlan(
                    category="probability_analysis",
                    method="conditional_probability",
                    intent_summary=f"Calculate conditional probability P({ev_val} | {cd_val}).",
                    required_columns=[ev_col, cd_col],
                    params={"event_col": ev_col, "event_val": ev_val, "cond_col": cd_col, "cond_val": cd_val},
                    planner_source="rule_engine",
                    confidence=0.94,
                )

    # 5. Basic Probability
    if any(k in q_norm for k in ("probability", "chance", "likelihood", "proportion of", "what percent of", "what percentage of")):
        if mentioned_vals:
            _, ev_col, ev_val = mentioned_vals[0]
            return AnalysisPlan(
                category="probability_analysis",
                method="basic_probability",
                intent_summary=f"Calculate empirical probability P({ev_val}).",
                required_columns=[ev_col],
                params={"event_col": ev_col, "event_val": ev_val},
                planner_source="rule_engine",
                confidence=0.93,
            )
        # If no category value matched, check distribution or expected value
        if any(k in q_norm for k in ("distribution", "normal", "bell curve")):
            col = _pick_numeric_col(df, mentioned_cols, ("sales", "profit", "monthly_spend"))
            if col:
                return AnalysisPlan(
                    category="probability_analysis",
                    method="probability_distribution",
                    intent_summary=f"Analyze probability distribution of {col}.",
                    required_columns=[col],
                    params={"column": col},
                    planner_source="rule_engine",
                )

    # 6. Expected Value
    if "expected value" in q_norm or "expect to earn" in q_norm or "expected profit" in q_norm or "expected sales" in q_norm:
        val_col = _pick_numeric_col(df, mentioned_cols, ("profit", "sales", "revenue", "monthly_spend"))
        grp_col = next((c for c in mentioned_cols if c != val_col and df[c].nunique() <= 20), None)
        if val_col:
            return AnalysisPlan(
                category="probability_analysis",
                method="expected_value",
                intent_summary=f"Compute expected value E[{val_col}].",
                required_columns=[c for c in [val_col, grp_col] if c],
                params={"value_col": val_col, "group_col": grp_col},
                planner_source="rule_engine",
                confidence=0.90,
            )

    # 7. Probability Distribution Fitting
    if any(k in q_norm for k in ("normal distribution", "probability distribution", "distribution fit", "is normally distributed", "bell curve")):
        col = _pick_numeric_col(df, mentioned_cols, ("sales", "profit", "quantity"))
        if col:
            return AnalysisPlan(
                category="probability_analysis",
                method="probability_distribution",
                intent_summary=f"Fit and test theoretical Normal probability distribution for {col}.",
                required_columns=[col],
                params={"column": col},
                planner_source="rule_engine",
                confidence=0.88,
            )

    # 8. Chi-square / Independence test
    if any(k in q_norm for k in ("chi square", "chi2", "independent", "independence", "contingency", "associated")):
        cat_candidates = [c for c in mentioned_cols if df[c].nunique(dropna=True) <= 20]
        if len(cat_candidates) < 2:
            cat_candidates = [c for c in df.columns if df[c].dtype == object and 2 <= df[c].nunique(dropna=True) <= 15][:2]
        if len(cat_candidates) >= 2:
            return AnalysisPlan(
                category="statistical_inference",
                method="chi_square_test",
                intent_summary=f"Run Chi-square test of independence between {cat_candidates[0]} and {cat_candidates[1]}.",
                required_columns=cat_candidates[:2],
                params={},
                planner_source="rule_engine",
                confidence=0.92,
            )

    # 9. ANOVA
    if "anova" in q_norm or ("across" in q_norm and any(k in q_norm for k in ("significant", "difference", "differ", "compare"))):
        metric = _pick_numeric_col(df, mentioned_cols, ("sales", "profit", "monthly_spend"))
        group = next((c for c in mentioned_cols if c != metric and 2 <= df[c].nunique() <= 20), None) or _pick_group_col(
            df, mentioned_cols, ("region", "product_category", "category", "segment")
        )
        if metric and group:
            return AnalysisPlan(
                category="statistical_inference",
                method="anova_test",
                intent_summary=f"Run One-Way ANOVA comparing {metric} across {group}.",
                required_columns=[group, metric],
                params={"group_col": group, "metric_col": metric},
                planner_source="rule_engine",
                confidence=0.92,
            )

    # 10. Z-test
    if "z test" in q_norm or "z-test" in question.lower() or "proportion test" in q_norm:
        metric = _pick_numeric_col(df, mentioned_cols, ("sales", "profit"))
        group = _pick_group_col(df, mentioned_cols, ("discount_applied", "discount", "region", "segment"))
        return AnalysisPlan(
            category="statistical_inference",
            method="hypothesis_z_test",
            intent_summary=f"Run Z-test on {metric or 'proportions'} by {group or 'groups'}.",
            required_columns=[c for c in [group, metric] if c],
            params={"group_col": group, "metric_col": metric},
            planner_source="rule_engine",
            confidence=0.88,
        )

    # 11. Hypothesis Testing / T-test ("significantly increase", "does offering discounts...", "t-test", "hypothesis")
    if any(k in q_norm for k in ("significant", "hypothesis", "t test", "p value", "increase", "decrease", "higher than", "lower than", "difference between", "impact of", "effect of", "offering discount")):
        # Check for "does offering discounts significantly increase sales?"
        disc_bin = next((c for c in df.columns if "discount_applied" in c.lower()), None)
        disc_num = next((c for c in df.columns if "discount" in c.lower()), None)
        metric = _pick_numeric_col(
            df,
            [c for c in mentioned_cols if "discount" not in c.lower()],
            ("sales", "revenue", "profit", "monthly_spend", "quantity"),
        )
        group = None
        if "discount" in q_norm and (disc_bin or disc_num):
            group = disc_bin or disc_num
        else:
            group = next((c for c in mentioned_cols if c != metric and 2 <= df[c].nunique() <= 20), None)
            if not group:
                group = _pick_group_col(df, mentioned_cols, ("discount_applied", "discount", "region", "segment"))

        if metric and group:
            # Check if two specific group values were mentioned
            group_vals = [v for _, c, v in mentioned_vals if c == group]
            alternative = "greater" if any(k in q_norm for k in ("increase", "higher than", "greater than")) else (
                "less" if any(k in q_norm for k in ("decrease", "lower than", "less than")) else "two-sided"
            )
            params: dict[str, Any] = {"metric_col": metric, "group_col": group, "alternative": alternative}
            if len(group_vals) >= 2:
                params["group_a"], params["group_b"] = group_vals[0], group_vals[1]
            # Auto-route to ANOVA if >2 groups and no pair specified
            is_multi = (not pd.api.types.is_numeric_dtype(df[group]) and df[group].nunique() > 2 and len(group_vals) < 2)
            return AnalysisPlan(
                category="statistical_inference",
                method="anova_test" if is_multi else "hypothesis_t_test",
                intent_summary=f"Test whether {metric} differs significantly by {group}.",
                required_columns=[group, metric],
                params=params,
                planner_source="rule_engine",
                confidence=0.92,
            )

    # 12. Confidence Interval
    if "confidence interval" in q_norm or "margin of error" in q_norm:
        col = _pick_numeric_col(df, mentioned_cols, ("sales", "profit", "monthly_spend"))
        if col:
            return AnalysisPlan(
                category="statistical_inference",
                method="confidence_interval",
                intent_summary=f"Estimate confidence interval for mean of {col}.",
                required_columns=[col],
                params={"column": col},
                planner_source="rule_engine",
                confidence=0.91,
            )

    # 13. Regression Analysis
    if "regression" in q_norm or "predict " in q_norm or "drivers of" in q_norm:
        mentioned_nums = [c for c in mentioned_cols if c in num_cols]
        target = _pick_numeric_col(df, mentioned_nums[:1], ("profit", "sales", "revenue"))
        feats = [c for c in mentioned_nums if c != target]
        if target:
            return AnalysisPlan(
                category="predictive_analytics",
                method="regression_analysis",
                intent_summary=f"Fit OLS regression model predicting {target}.",
                required_columns=[target] + feats,
                params={"target_col": target, "feature_cols": feats},
                planner_source="rule_engine",
                confidence=0.90,
            )

    # 14. Correlation Matrix
    if "correlation matrix" in q_norm or "all correlations" in q_norm or "heatmap" in q_norm:
        return AnalysisPlan(
            category="descriptive_statistics",
            method="correlation_matrix",
            intent_summary="Compute Pearson correlation matrix across all numeric columns.",
            required_columns=num_cols,
            params={},
            planner_source="rule_engine",
            confidence=0.92,
        )

    # 15. Correlation / Relationship / Covariance
    if any(k in q_norm for k in ("correlat", "relationship", "covariance", "pearson", "spearman", "link between", "related")):
        mentioned_nums = [c for c in mentioned_cols if c in num_cols]
        # Prefer Discount & Profit if mentioned even partially
        if len(mentioned_nums) >= 2:
            pair = mentioned_nums[:2]
        else:
            pair = [c for c in ("Discount", "Profit") if c in num_cols] if ("discount" in q_norm and "profit" in q_norm) else num_cols[:2]
        if len(pair) >= 2:
            corr_type = "spearman" if "spearman" in q_norm else ("pearson" if "pearson" in q_norm else "auto")
            return AnalysisPlan(
                category="descriptive_statistics",
                method="correlation",
                intent_summary=f"Analyze correlation and covariance between {pair[0]} and {pair[1]}.",
                required_columns=pair,
                params={"method": corr_type},
                planner_source="rule_engine",
                confidence=0.94,
            )

    # 16. Descriptive Statistics (mean, median, mode, variance, std, min, max, quartile, percentile, summary)
    if any(k in q_norm for k in ("mean", "average", "median", "mode", "variance", "std", "standard deviation", "minimum", "maximum", "min", "max", "quartile", "percentile", "iqr", "summary", "describe", "distribution", "stats", "statistics")):
        col = _pick_numeric_col(df, mentioned_cols, ("sales", "profit", "monthly_spend", "quantity"))
        if col:
            return AnalysisPlan(
                category="descriptive_statistics",
                method="descriptive_summary",
                intent_summary=f"Compute descriptive statistics for {col}.",
                required_columns=[col],
                params={"column": col},
                planner_source="rule_engine",
                confidence=0.90,
            )

    # 16b. Group ranking ("which region/category/product has highest/lowest X", "top 5 ...")
    if any(k in q_norm for k in ("highest", "lowest", "most ", "least ", "top ", "bottom ", "best ", "worst ", "maximum", "minimum", "largest", "smallest")) and not any(
        k in q_norm for k in ("mean median", "quartiles", "percentiles", "std deviation", "standard deviation", "variance")
    ):
        cat_hits = [c for c in mentioned_cols if not pd.api.types.is_numeric_dtype(df[c]) and 2 <= df[c].nunique(dropna=True) <= 40]
        num_hits = [c for c in mentioned_cols if c in num_cols]
        m_top = re.search(r"(?:top|bottom)\s+(\d+)", q_norm)
        top_n = int(m_top.group(1)) if m_top else 10
        direction = "min" if any(k in q_norm for k in ("lowest", "least", "bottom", "worst", "minimum", "smallest", "lower")) else "max"
        if cat_hits or "which " in q_norm or "top " in q_norm or "bottom " in q_norm:
            grp_col = cat_hits[0] if cat_hits else _pick_group_col(df, mentioned_cols, ("product_category", "category", "region", "segment", "department", "product"))
            met_col = num_hits[0] if num_hits else _pick_numeric_col(df, [], ("sales", "revenue", "profit", "discount", "spend", "amount"))
            if grp_col:
                return AnalysisPlan(
                    category="exploratory_qa",
                    method="group_ranking",
                    intent_summary=f"Rank {grp_col} by {met_col or 'count'} ({'lowest' if direction == 'min' else 'highest'}).",
                    required_columns=[c for c in [grp_col, met_col] if c],
                    params={"group_col": grp_col, "metric_col": met_col, "direction": direction, "top_n": top_n, "agg": "auto"},
                    planner_source="rule_engine",
                    confidence=0.91,
                )

    # 16c. Simple Aggregations ("total sales", "sum of profit", "how many customers")
    if any(k in q_norm for k in ("total ", "sum of ", "how many ", "count of ", "number of ")):
        agg = "count" if any(k in q_norm for k in ("how many", "count of", "number of")) else "sum"
        met_col = _pick_numeric_col(df, mentioned_cols, ("sales", "revenue", "profit", "amount", "spend")) if agg != "count" else None
        f_col, f_val = (mentioned_vals[0][1], mentioned_vals[0][2]) if mentioned_vals else (None, None)
        return AnalysisPlan(
            category="exploratory_qa",
            method="aggregation_query",
            intent_summary=f"Compute {agg} for {met_col or 'records'}.",
            required_columns=[c for c in [met_col, f_col] if c],
            params={"metric_col": met_col, "agg": agg, "filter_col": f_col, "filter_val": f_val},
            planner_source="rule_engine",
            confidence=0.88,
        )

    # Fallback: If two numeric columns were mentioned, run correlation; else describe numeric col; else smart business advisory!
    mentioned_nums = [c for c in mentioned_cols if c in num_cols]
    if len(mentioned_nums) >= 2:
        return AnalysisPlan(
            category="descriptive_statistics",
            method="correlation",
            intent_summary=f"Explore relationship between {mentioned_nums[0]} and {mentioned_nums[1]}.",
            required_columns=mentioned_nums[:2],
            params={"method": "auto"},
            planner_source="rule_engine",
            confidence=0.70,
        )
    if mentioned_nums:
        return AnalysisPlan(
            category="descriptive_statistics",
            method="descriptive_summary",
            intent_summary=f"Compute summary statistics for {mentioned_nums[0]}.",
            required_columns=[mentioned_nums[0]],
            params={"column": mentioned_nums[0]},
            planner_source="rule_engine",
            confidence=0.70,
        )

    return AnalysisPlan(
        category="business_advisory",
        method="business_advisory",
        intent_summary="Provide data-backed business insights and opportunities from the uploaded dataset.",
        required_columns=[],
        params={},
        planner_source="rule_engine",
        confidence=0.55,
    )


def _plan_with_openai(question: str, dataset_id: str, df: pd.DataFrame) -> AnalysisPlan | None:
    client = config.get_openai_client()
    if client is None:
        return None
    schema = data_manager.schema_summary_for_llm(dataset_id)

    system_prompt = """You are a senior Statistician & Data Analyst query planner.
Given a user's business question and a dataset schema, output ONLY a JSON object with this exact shape:
{
  "category": "descriptive_statistics" | "probability_analysis" | "statistical_inference" | "predictive_analytics" | "data_limitation",
  "method": one of ["descriptive_summary","correlation","correlation_matrix","basic_probability","conditional_probability","bayes_theorem","expected_value","probability_distribution","hypothesis_t_test","hypothesis_z_test","chi_square_test","anova_test","confidence_interval","regression_analysis","churn_prediction","sales_forecasting","data_limitation"],
  "intent_summary": "concise 1-sentence summary",
  "required_columns": ["ExactColName", ...],
  "params": { ...method-specific parameters using EXACT column names and values from sample_values... },
  "confidence": 0.0 to 1.0
}

Parameter rules:
- descriptive_summary: {"column": "ExactNumericCol"}
- correlation: {"method": "auto"|"pearson"|"spearman"} and required_columns=[x_col, y_col]
- correlation_matrix: {}
- basic_probability: {"event_col": "ExactCol", "event_val": "ExactVal"}
- conditional_probability: {"event_col": "A_col", "event_val": "A_val", "cond_col": "B_col", "cond_val": "B_val"}  (for P(A | B))
- bayes_theorem: {"event_col": "H_col", "event_val": "H_val", "cond_col": "E_col", "cond_val": "E_val"}
- expected_value: {"value_col": "ExactNumericCol", "group_col": optional "ExactCatCol"}
- probability_distribution: {"column": "ExactNumericCol"}
- hypothesis_t_test: {"metric_col": "ExactNumericCol", "group_col": "ExactGroupCol", "group_a": optional, "group_b": optional, "alternative": "two-sided"|"greater"|"less", "pop_mean": optional number}
- hypothesis_z_test: {"metric_col": "ExactCol", "group_col": "ExactGroupCol", "event_val": optional}
- chi_square_test: required_columns=[col1, col2]
- anova_test: {"group_col": "ExactCatCol", "metric_col": "ExactNumericCol"}
- confidence_interval: {"column": "ExactNumericCol"}
- regression_analysis: {"target_col": "ExactNumericCol", "feature_cols": ["ExactNumCol", ...]}
- churn_prediction: {"target_col": "ExactBinaryChurnCol"}
- sales_forecasting: {"date_col": "ExactDateCol", "metric_col": "ExactNumericCol", "horizon": integer months}
- data_limitation: {"reason": "...", "details": ["..."]}  (Use this if dataset truly lacks required data!)

NEVER invent column names not in the schema."""

    try:
        resp = client.chat.completions.create(
            model=config.active_model,
            temperature=0.0,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": json.dumps({"schema": schema, "question": question})},
            ],
            timeout=15.0,
        )
        raw = resp.choices[0].message.content or "{}"
        data = json.loads(raw)
        method = data.get("method", "data_limitation")
        if method not in SUPPORTED_METHODS:
            return None
        req_cols = [c for c in data.get("required_columns", []) if c in df.columns]
        return AnalysisPlan(
            category=data.get("category", "descriptive_statistics"),
            method=method,
            intent_summary=data.get("intent_summary", question),
            required_columns=req_cols,
            params=data.get("params", {}),
            planner_source="openai",
            confidence=float(data.get("confidence", 0.9)),
        )
    except Exception:
        return None


def select_analysis_plan(question: str, dataset_id: str, df: pd.DataFrame) -> AnalysisPlan:
    """Choose the best statistical plan using OpenAI (if configured) with safe rule fallback."""
    if config.has_openai():
        llm_plan = _plan_with_openai(question, dataset_id, df)
        if llm_plan is not None:
            return llm_plan
    return _plan_with_rules(question, df)
