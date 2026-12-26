"""General-purpose business Q&A handlers (time ranking, group ranking, aggregations, advisory).

Ensures VeriStat AI accurately answers everyday business questions even offline
without requiring an external LLM API key.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from .models import (
    AnalysisPlan,
    CalculationDetails,
    ResultSummary,
    StatisticalMethodInfo,
    VisualizationPayload,
)
from .validators import fmt_num, safe_float

_BLUE = "#2563eb"
_TEAL = "#0d9488"
_AMBER = "#d97706"
_MUTED = "#94a3b8"
_MONTH_ORDER = [
    "january", "february", "march", "april", "may", "june",
    "july", "august", "september", "october", "november", "december",
    "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "sept", "oct", "nov", "dec",
]


def _layout(fig: go.Figure, title: str, x_title: str = "", y_title: str = "", height: int = 360) -> dict[str, Any]:
    fig.update_layout(
        title=dict(text=title, font=dict(size=14.5, color="#0f172a"), x=0.02),
        xaxis=dict(title=x_title, gridcolor="#e2e8f0"),
        yaxis=dict(title=y_title, gridcolor="#e2e8f0"),
        plot_bgcolor="#ffffff",
        paper_bgcolor="#ffffff",
        font=dict(family="Inter, system-ui, sans-serif", size=12, color="#334155"),
        margin=dict(l=54, r=24, t=48, b=52),
        height=height,
        showlegend=False,
    )
    return fig.to_plotly_json()


def _detect_month_like_col(df: pd.DataFrame) -> str | None:
    for col in df.columns:
        lc = col.lower()
        if "month" in lc:
            return col
        if df[col].dtype == object:
            vals = set(df[col].dropna().astype(str).str.strip().str.lower().unique()[:20])
            if len(vals) >= 3 and len(vals & set(_MONTH_ORDER)) >= 3:
                return col
    return None


def _detect_date_col(df: pd.DataFrame) -> str | None:
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col
    for col in df.columns:
        if any(k in col.lower() for k in ("date", "timestamp", "time", "created")):
            parsed = pd.to_datetime(df[col], errors="coerce", format="mixed")
            if parsed.notna().mean() > 0.6:
                return col
    return None


def handle_time_ranking(df: pd.DataFrame, plan: AnalysisPlan, alpha: float = 0.05) -> dict[str, Any]:
    """Answer 'which month/year/quarter/day had highest/lowest X?' accurately."""
    metric_col = plan.params.get("metric_col")
    granularity = str(plan.params.get("granularity", "month")).lower()  # month | year | quarter | weekday
    direction = str(plan.params.get("direction", "max")).lower()  # max | min
    agg = str(plan.params.get("agg", "auto")).lower()

    if not metric_col or metric_col not in df.columns:
        nums = df.select_dtypes(include=[np.number]).columns.tolist()
        metric_col = nums[0] if nums else None

    if not metric_col:
        return {
            "method_info": StatisticalMethodInfo(
                category="data_limitation",
                method_name="Time-Based Ranking Check",
                formula="N/A",
                assumptions=["Dataset requires a numeric column to rank over time."],
            ),
            "calculation": CalculationDetails(
                sample_size=0,
                total_rows_in_dataset=len(df),
                formula_substituted="No numeric measure found.",
            ),
            "result": ResultSummary(
                headline_value="No Numeric Metric Found",
                warnings=["Upload a dataset with at least one numeric column (e.g., Sales, Discount, Profit)."],
            ),
            "visualization": VisualizationPayload(chart_type="none"),
            "facts": {"kind": "data_limitation", "limitation_message": "No numeric column found to rank by time."},
            "limitations": ["No numeric column found in this dataset."],
        }

    # Choose smart default aggregation: mean for rates/discounts/scores, sum for sales/revenue/profit/quantity
    if agg == "auto":
        ml = metric_col.lower()
        if any(k in ml for k in ("discount", "rate", "pct", "percent", "ratio", "score", "rating", "price", "age", "avg", "mean", "margin")):
            agg = "mean"
        else:
            agg = "sum"

    date_col = _detect_date_col(df)
    month_col = _detect_month_like_col(df)

    work = df.copy()
    work[metric_col] = pd.to_numeric(work[metric_col], errors="coerce")
    work = work.dropna(subset=[metric_col])

    # Determine period label series
    period_label = ""
    if date_col:
        dt = pd.to_datetime(work[date_col], errors="coerce", format="mixed")
        work = work.loc[dt.notna()].copy()
        dt = dt.loc[dt.notna()]
        if granularity == "year":
            work["_period"] = dt.dt.strftime("%Y")
            period_label = "Year"
        elif granularity == "quarter":
            work["_period"] = dt.dt.year.astype(str) + "-Q" + dt.dt.quarter.astype(str)
            period_label = "Quarter"
        elif granularity == "weekday":
            work["_period"] = dt.dt.day_name()
            period_label = "Day of Week"
        else:
            # If question specifically asks about calendar month ("which month" without year), group by Year-Month if >12 months else Month name
            n_ym = dt.dt.to_period("M").nunique()
            if n_ym <= 12 or "year" in plan.intent_summary.lower():
                work["_period"] = dt.dt.strftime("%Y-%m")
                period_label = "Month"
            else:
                work["_period"] = dt.dt.strftime("%Y-%m")
                period_label = "Year-Month"
        source_col = date_col
    elif month_col:
        work = work.dropna(subset=[month_col]).copy()
        work["_period"] = work[month_col].astype(str).str.strip()
        period_label = month_col
        source_col = month_col
    else:
        return {
            "method_info": StatisticalMethodInfo(
                category="data_limitation",
                method_name="Time-Based Ranking Check",
                formula="N/A",
                assumptions=["Time-based questions require a date, timestamp, or month column."],
            ),
            "calculation": CalculationDetails(
                sample_size=0,
                total_rows_in_dataset=len(df),
                formula_substituted="No date/month column detected in this dataset.",
                steps=[f"Available columns: {', '.join(df.columns.tolist())}"],
            ),
            "result": ResultSummary(
                headline_value="No Date/Month Column",
                warnings=[
                    f"This dataset ({len(df):,} rows) does not contain a Date or Month column, so I cannot determine which month had the highest/lowest {metric_col}."
                ],
            ),
            "visualization": VisualizationPayload(chart_type="none"),
            "facts": {
                "kind": "data_limitation",
                "limitation_message": (
                    f"This dataset does not contain a Date or Month column, so I cannot determine which month had the highest or lowest **{metric_col}**. "
                    f"Available columns are: {', '.join(df.columns.tolist())}. Ask which category/group has the highest {metric_col} instead!"
                ),
            },
            "limitations": ["No date or month column exists in the uploaded dataset."],
        }

    grouped = work.groupby("_period")[metric_col].agg(["count", "sum", "mean", "min", "max"]).reset_index()
    if grouped.empty:
        return {
            "method_info": StatisticalMethodInfo(category="data_limitation", method_name="Time Ranking", formula="N/A"),
            "calculation": CalculationDetails(sample_size=0, total_rows_in_dataset=len(df), formula_substituted="No valid period records."),
            "result": ResultSummary(headline_value="No Data"),
            "visualization": VisualizationPayload(chart_type="none"),
            "facts": {"kind": "data_limitation", "limitation_message": "No valid timestamped values found."},
            "limitations": ["No valid timestamped records found."],
        }

    metric_key = "mean" if agg == "mean" else ("max" if agg == "max" else ("min" if agg == "min" else "sum"))
    grouped_ranked = grouped.sort_values(metric_key, ascending=(direction == "min")).reset_index(drop=True)
    winner = grouped_ranked.iloc[0]
    runner_up = grouped_ranked.iloc[1] if len(grouped_ranked) > 1 else None
    bottom = grouped_ranked.iloc[-1]

    # Sort chronologically for clean chart display
    chron = grouped.sort_values("_period").reset_index(drop=True)
    winner_name = str(winner["_period"])
    winner_val = float(winner[metric_key])
    agg_label = {"sum": "Total", "mean": "Average", "max": "Maximum", "min": "Minimum"}.get(metric_key, "Total")
    dir_word = "lowest" if direction == "min" else "highest"

    bar_colors = [_AMBER if str(p) == winner_name else _BLUE for p in chron["_period"].tolist()]
    fig = go.Figure(
        go.Bar(
            x=chron["_period"].astype(str).tolist(),
            y=[safe_float(v, 2) for v in chron[metric_key].tolist()],
            marker_color=bar_colors,
            text=[fmt_num(v, 2) for v in chron[metric_key].tolist()],
            textposition="auto",
        )
    )
    plotly_fig = _layout(
        fig,
        f"{agg_label} {metric_col} by {period_label} ({dir_word.title()}: {winner_name})",
        x_title=period_label,
        y_title=f"{agg_label} {metric_col}",
    )

    table_rows = [
        [
            str(r["_period"]),
            f"{int(r['count']):,}",
            fmt_num(r["sum"], 2),
            fmt_num(r["mean"], 2),
            fmt_num(r["max"], 2),
        ]
        for _, r in grouped_ranked.head(15).iterrows()
    ]

    overall_avg = float(grouped[metric_key].mean())
    diff_vs_avg = ((winner_val - overall_avg) / abs(overall_avg) * 100.0) if overall_avg != 0 else 0.0

    # Extra insight if calendar month aggregation differs from Year-Month
    cal_month_note = ""
    if date_col and granularity == "month":
        dt_full = pd.to_datetime(work[date_col], errors="coerce", format="mixed")
        work["_cal_m"] = dt_full.dt.strftime("%B")
        cm = work.groupby("_cal_m")[metric_col].agg(metric_key).sort_values(ascending=(direction == "min"))
        if len(cm) >= 2 and grouped["_period"].nunique() > 12:
            cal_month_note = f"Across all years combined, calendar month **{cm.index[0]}** had the {dir_word} {agg_label.lower()} **{metric_col}** ({fmt_num(cm.iloc[0], 2)})."

    return {
        "method_info": StatisticalMethodInfo(
            category="exploratory_qa",
            method_name=f"Time-Series Grouping & Ranking ({agg_label} by {period_label})",
            formula=f"arg{direction}_t [ {agg_label}({metric_col} | {source_col} ∈ period t) ]",
            probability_kind="not_applicable",
            assumptions=[
                f"Grouped {len(work):,} valid records by '{source_col}' into {len(grouped)} {period_label.lower()} periods.",
                f"Missing values in '{metric_col}' or '{source_col}' excluded ({len(df) - len(work):,} rows).",
            ],
            assumption_checks=[],
        ),
        "calculation": CalculationDetails(
            sample_size=len(work),
            total_rows_in_dataset=len(df),
            missing_excluded=len(df) - len(work),
            unit_of_analysis=f"{len(grouped)} {period_label.lower()} periods",
            formula_substituted=f"{dir_word.title()} {period_label}: {winner_name} → {agg_label} {metric_col} = {fmt_num(winner_val, 2)} (avg across periods = {fmt_num(overall_avg, 2)})",
            steps=[
                f"Aggregated '{metric_col}' by '{source_col}' ({period_label}) using {agg_label.lower()}.",
                f"Ranked all {len(grouped)} periods in {'ascending' if direction == 'min' else 'descending'} order.",
                f"#1 {period_label}: {winner_name} with {agg_label.lower()} = {fmt_num(winner_val, 2)} (n={int(winner['count']):,} rows).",
                f"Runner-up: {runner_up['_period']} ({fmt_num(runner_up[metric_key], 2)})." if runner_up is not None else "Only 1 period available.",
                f"Opposite extreme: {bottom['_period']} ({fmt_num(bottom[metric_key], 2)}).",
            ],
            raw_metrics={
                "winner_period": winner_name,
                "winner_value": safe_float(winner_val, 4),
                "winner_count": int(winner["count"]),
                "runner_up_period": str(runner_up["_period"]) if runner_up is not None else None,
                "runner_up_value": safe_float(runner_up[metric_key], 4) if runner_up is not None else None,
                "overall_period_avg": safe_float(overall_avg, 4),
                "diff_vs_avg_pct": safe_float(diff_vs_avg, 2),
                "metric_col": metric_col,
                "period_label": period_label,
                "agg_label": agg_label,
                "direction": dir_word,
            },
        ),
        "result": ResultSummary(
            headline_value=f"{winner_name}: {fmt_num(winner_val, 2)}",
            percentage=f"{diff_vs_avg:+.1f}% vs period avg",
            key_metrics=[
                {"label": f"{dir_word.title()} {period_label}", "value": winner_name},
                {"label": f"{agg_label} {metric_col}", "value": fmt_num(winner_val, 2)},
                {"label": "Records in Period", "value": f"{int(winner['count']):,}"},
                {"label": "Avg Across Periods", "value": fmt_num(overall_avg, 2)},
                {"label": "vs Avg", "value": f"{diff_vs_avg:+.1f}%"},
            ],
            decision=f"{winner_name} ranks #1 for {dir_word} {agg_label.lower()} {metric_col}.",
        ),
        "visualization": VisualizationPayload(
            chart_type="bar",
            title=f"{agg_label} {metric_col} by {period_label}",
            plotly_figure=plotly_fig,
            table={
                "headers": [period_label, "Records", f"Total {metric_col}", f"Avg {metric_col}", f"Max {metric_col}"],
                "rows": table_rows,
            },
        ),
        "facts": {
            "kind": "time_ranking",
            "winner_period": winner_name,
            "winner_value": safe_float(winner_val, 2),
            "winner_count": int(winner["count"]),
            "runner_up": str(runner_up["_period"]) if runner_up is not None else None,
            "runner_up_value": safe_float(runner_up[metric_key], 2) if runner_up is not None else None,
            "overall_period_avg": safe_float(overall_avg, 2),
            "diff_vs_avg_pct": safe_float(diff_vs_avg, 1),
            "metric_col": metric_col,
            "period_label": period_label,
            "agg_label": agg_label,
            "direction": dir_word,
            "cal_month_note": cal_month_note,
            "n_periods": len(grouped),
            "n": len(work),
        },
        "limitations": [],
    }


def handle_group_ranking(df: pd.DataFrame, plan: AnalysisPlan, alpha: float = 0.05) -> dict[str, Any]:
    """Answer 'which category/region/group has highest/lowest X?' or 'top N groups'."""
    group_col = plan.params.get("group_col")
    metric_col = plan.params.get("metric_col")
    direction = str(plan.params.get("direction", "max")).lower()
    top_n = int(plan.params.get("top_n", 10))
    agg = str(plan.params.get("agg", "auto")).lower()

    if not group_col or group_col not in df.columns:
        cats = [c for c in df.columns if 2 <= df[c].nunique(dropna=True) <= 40 and not pd.api.types.is_numeric_dtype(df[c])]
        group_col = cats[0] if cats else None
    if not group_col:
        return handle_business_advisory(df, plan, alpha)

    if metric_col and metric_col in df.columns:
        work = df[[group_col, metric_col]].copy()
        work[metric_col] = pd.to_numeric(work[metric_col], errors="coerce")
        work = work.dropna()
        if agg == "auto":
            ml = metric_col.lower()
            agg = "mean" if any(k in ml for k in ("discount", "rate", "pct", "ratio", "score", "rating", "age", "income", "price", "avg")) else "sum"
        grouped = work.groupby(group_col)[metric_col].agg(["count", "sum", "mean", "median"]).reset_index()
        metric_key = "mean" if agg == "mean" else "sum"
        agg_label = "Average" if metric_key == "mean" else "Total"
        display_metric = metric_col
    else:
        work = df[[group_col]].dropna().copy()
        grouped = work[group_col].value_counts().reset_index()
        grouped.columns = [group_col, "count"]
        grouped["sum"] = grouped["count"]
        grouped["mean"] = grouped["count"] / max(len(work), 1) * 100.0
        grouped["median"] = grouped["count"]
        metric_key = "count"
        agg_label = "Count"
        display_metric = "Records"

    if grouped.empty:
        return handle_business_advisory(df, plan, alpha)

    ranked = grouped.sort_values(metric_key, ascending=(direction == "min")).reset_index(drop=True)
    shown = ranked.head(max(1, min(top_n, 15)))
    winner = ranked.iloc[0]
    dir_word = "lowest" if direction == "min" else "highest"

    fig = go.Figure(
        go.Bar(
            x=shown[group_col].astype(str).tolist(),
            y=[safe_float(v, 2) for v in shown[metric_key].tolist()],
            marker_color=[_TEAL if i == 0 else _MUTED for i in range(len(shown))],
            text=[fmt_num(v, 2) for v in shown[metric_key].tolist()],
            textposition="auto",
        )
    )
    plotly_fig = _layout(
        fig,
        f"{agg_label} {display_metric} by {group_col} ({dir_word.title()}: {winner[group_col]})",
        x_title=group_col,
        y_title=f"{agg_label} {display_metric}",
    )

    headers = [group_col, "Records", f"Total {display_metric}", f"Avg {display_metric}"] if display_metric != "Records" else [group_col, "Count", "Share (%)"]
    rows = (
        [[str(r[group_col]), f"{int(r['count']):,}", fmt_num(r["sum"], 2), fmt_num(r["mean"], 2)] for _, r in shown.iterrows()]
        if display_metric != "Records"
        else [[str(r[group_col]), f"{int(r['count']):,}", f"{r['mean']:.1f}%"] for _, r in shown.iterrows()]
    )

    return {
        "method_info": StatisticalMethodInfo(
            category="exploratory_qa",
            method_name=f"Group Aggregation & Ranking ({agg_label} by {group_col})",
            formula=f"arg{direction}_g [ {agg_label}({display_metric} | {group_col} = g) ]",
            probability_kind="not_applicable",
            assumptions=[f"Computed across {len(work):,} complete observations ({len(df) - len(work):,} missing excluded)."],
        ),
        "calculation": CalculationDetails(
            sample_size=len(work),
            total_rows_in_dataset=len(df),
            missing_excluded=len(df) - len(work),
            unit_of_analysis=f"{len(ranked)} groups in {group_col}",
            formula_substituted=f"{dir_word.title()} {group_col}: '{winner[group_col]}' = {fmt_num(winner[metric_key], 2)} (n={int(winner['count']):,})",
            steps=[
                f"Grouped '{display_metric}' by '{group_col}' ({len(ranked)} unique groups).",
                f"Sorted {'ascending' if direction == 'min' else 'descending'} by {agg_label.lower()}.",
                f"#1: {winner[group_col]} = {fmt_num(winner[metric_key], 2)} ({int(winner['count']):,} rows).",
            ],
            raw_metrics={
                "winner_group": str(winner[group_col]),
                "winner_value": safe_float(winner[metric_key], 4),
                "group_col": group_col,
                "metric_col": display_metric,
                "agg_label": agg_label,
                "direction": dir_word,
                "n_groups": len(ranked),
            },
        ),
        "result": ResultSummary(
            headline_value=f"{winner[group_col]}: {fmt_num(winner[metric_key], 2)}",
            key_metrics=[
                {"label": f"{dir_word.title()} Group", "value": str(winner[group_col])},
                {"label": f"{agg_label} {display_metric}", "value": fmt_num(winner[metric_key], 2)},
                {"label": "Group Records", "value": f"{int(winner['count']):,}"},
                {"label": "Total Groups", "value": str(len(ranked))},
            ],
        ),
        "visualization": VisualizationPayload(
            chart_type="bar",
            title=f"{agg_label} {display_metric} by {group_col}",
            plotly_figure=plotly_fig,
            table={"headers": headers, "rows": rows},
        ),
        "facts": {
            "kind": "group_ranking",
            "winner_group": str(winner[group_col]),
            "winner_value": safe_float(winner[metric_key], 2),
            "winner_count": int(winner["count"]),
            "group_col": group_col,
            "metric_col": display_metric,
            "agg_label": agg_label,
            "direction": dir_word,
            "n": len(work),
        },
        "limitations": [],
    }


def handle_aggregation_query(df: pd.DataFrame, plan: AnalysisPlan, alpha: float = 0.05) -> dict[str, Any]:
    """Answer simple totals/averages/counts (e.g., 'total sales', 'how many customers', 'avg discount')."""
    metric_col = plan.params.get("metric_col")
    agg = str(plan.params.get("agg", "sum")).lower()
    filter_col = plan.params.get("filter_col")
    filter_val = plan.params.get("filter_val")

    work = df.copy()
    filter_desc = "entire dataset"
    if filter_col and filter_val and filter_col in work.columns:
        mask = work[filter_col].astype(str).str.strip().str.lower().str.contains(str(filter_val).strip().lower(), regex=False, na=False)
        work = work.loc[mask].copy()
        filter_desc = f"{filter_col} = '{filter_val}'"

    if agg == "count" or not metric_col or metric_col not in work.columns:
        count_val = int(len(work))
        pct = count_val / max(len(df), 1) * 100.0
        fig = go.Figure(go.Bar(x=[filter_desc, "Rest of Dataset"], y=[count_val, max(len(df) - count_val, 0)], marker_color=[_BLUE, _MUTED], text=[f"{count_val:,}", f"{max(len(df)-count_val,0):,}"], textposition="auto"))
        plotly_fig = _layout(fig, f"Record Count ({filter_desc})", y_title="Count")
        return {
            "method_info": StatisticalMethodInfo(
                category="exploratory_qa",
                method_name="Filtered Record Count",
                formula=f"Count(rows where {filter_desc})",
            ),
            "calculation": CalculationDetails(
                sample_size=count_val,
                total_rows_in_dataset=len(df),
                formula_substituted=f"Matched {count_val:,} of {len(df):,} total rows ({pct:.2f}%).",
                steps=[f"Filtered dataset by {filter_desc}.", f"Counted {count_val:,} matching records."],
                raw_metrics={"count": count_val, "pct": safe_float(pct, 2), "filter_desc": filter_desc},
            ),
            "result": ResultSummary(
                headline_value=f"{count_val:,} records",
                percentage=f"{pct:.2f}% of dataset",
                key_metrics=[{"label": "Matching Records", "value": f"{count_val:,}"}, {"label": "Total Rows", "value": f"{len(df):,}"}, {"label": "Share", "value": f"{pct:.1f}%"}],
            ),
            "visualization": VisualizationPayload(chart_type="bar", title="Count Comparison", plotly_figure=plotly_fig),
            "facts": {"kind": "aggregation", "agg": "count", "value": count_val, "metric_col": "records", "filter_desc": filter_desc, "n": len(df), "pct": safe_float(pct, 2)},
            "limitations": [],
        }

    s = pd.to_numeric(work[metric_col], errors="coerce").dropna()
    if s.empty:
        return handle_business_advisory(df, plan, alpha)

    val_map = {"sum": float(s.sum()), "mean": float(s.mean()), "median": float(s.median()), "min": float(s.min()), "max": float(s.max())}
    val = val_map.get(agg, float(s.sum()))
    agg_label = {"sum": "Total", "mean": "Average", "median": "Median", "min": "Minimum", "max": "Maximum"}.get(agg, "Total")

    fig = go.Figure(go.Histogram(x=s.tolist(), nbinsx=min(25, max(8, int(np.sqrt(len(s))))), marker_color=_BLUE, opacity=0.82))
    plotly_fig = _layout(fig, f"{agg_label} {metric_col} ({filter_desc}): {fmt_num(val, 2)}", x_title=metric_col, y_title="Count")

    return {
        "method_info": StatisticalMethodInfo(
            category="exploratory_qa",
            method_name=f"Dataset Aggregation ({agg_label} of {metric_col})",
            formula=f"{agg.upper()}({metric_col} | {filter_desc})",
        ),
        "calculation": CalculationDetails(
            sample_size=len(s),
            total_rows_in_dataset=len(df),
            missing_excluded=len(work) - len(s),
            formula_substituted=f"{agg_label}({metric_col}) = {fmt_num(val, 2)} across n = {len(s):,} rows ({filter_desc})",
            steps=[f"Applied filter: {filter_desc}.", f"Computed Sum={fmt_num(s.sum(), 2)}, Mean={fmt_num(s.mean(), 2)}, Median={fmt_num(s.median(), 2)}, Min={fmt_num(s.min(), 2)}, Max={fmt_num(s.max(), 2)}."],
            raw_metrics={"agg": agg, "value": safe_float(val, 4), "sum": safe_float(s.sum(), 4), "mean": safe_float(s.mean(), 4), "n": len(s)},
        ),
        "result": ResultSummary(
            headline_value=f"{agg_label} {metric_col}: {fmt_num(val, 2)}",
            key_metrics=[
                {"label": f"{agg_label} {metric_col}", "value": fmt_num(val, 2)},
                {"label": "Average", "value": fmt_num(s.mean(), 2)},
                {"label": "Min – Max", "value": f"{fmt_num(s.min(), 2)} – {fmt_num(s.max(), 2)}"},
                {"label": "Sample Size", "value": f"{len(s):,}"},
            ],
        ),
        "visualization": VisualizationPayload(chart_type="histogram", title=f"Distribution of {metric_col}", plotly_figure=plotly_fig),
        "facts": {"kind": "aggregation", "agg": agg_label, "value": safe_float(val, 2), "metric_col": metric_col, "filter_desc": filter_desc, "n": len(s)},
        "limitations": [],
    }


def handle_business_advisory(df: pd.DataFrame, plan: AnalysisPlan, alpha: float = 0.05) -> dict[str, Any]:
    """Answer open-ended business/strategy questions ('what offer increases sales with good profit?', 'key insights')."""
    nums = [c for c in df.select_dtypes(include=[np.number]).columns if df[c].nunique(dropna=True) > 1]
    cats = [c for c in df.columns if 2 <= df[c].nunique(dropna=True) <= 20 and not pd.api.types.is_numeric_dtype(df[c])]
    date_col = _detect_date_col(df)

    # Identify key business columns dynamically
    def _find(cols: list[str], *kws: str) -> str | None:
        for kw in kws:
            for c in cols:
                if kw in c.lower():
                    return c
        return None

    sales_col = _find(nums, "sales", "revenue", "amount", "spend", "purchase", "value", "total", "income") or (nums[0] if nums else None)
    profit_col = _find([c for c in nums if c != sales_col], "profit", "margin", "net", "earnings")
    disc_col = _find(nums + cats, "discount", "promo", "coupon", "offer")
    seg_col = _find(cats, "category", "product", "segment", "department", "region", "tier", "type", "channel") or (cats[0] if cats else None)
    income_col = _find(nums, "income", "salary", "budget", "clv")

    insights: list[str] = []
    offer_strategies: list[str] = []
    kpis: list[dict[str, str]] = [{"label": "Rows Analyzed", "value": f"{len(df):,}"}]
    chart_fig = None
    table_payload = None

    # 1. Analyze segment performance to ground offer recommendations
    if seg_col and sales_col:
        seg_df = df[[seg_col, sales_col]].copy()
        seg_df[sales_col] = pd.to_numeric(seg_df[sales_col], errors="coerce")
        seg_df = seg_df.dropna()
        if not seg_df.empty:
            grp = seg_df.groupby(seg_col)[sales_col].agg(["count", "sum", "mean"]).sort_values("mean", ascending=False)
            top_seg = str(grp.index[0])
            top_avg = float(grp.iloc[0]["mean"])
            low_seg = str(grp.index[-1])
            low_avg = float(grp.iloc[-1]["mean"])
            insights.append(f"**{top_seg}** leads in average **{sales_col}** ({fmt_num(top_avg, 2)}/record, n={int(grp.iloc[0]['count']):,}), while **{low_seg}** trails at {fmt_num(low_avg, 2)}.")
            offer_strategies.append(f"**Bundle & Cross-Sell (Margin-Safe):** Pair popular **{top_seg}** items with slower **{low_seg}** items in a value bundle ('Buy A + B, save on B') rather than cutting prices across the board.")
            kpis.append({"label": f"Top {seg_col}", "value": top_seg[:18]})
            kpis.append({"label": f"Avg {sales_col}", "value": fmt_num(seg_df[sales_col].mean(), 2)})

            fig = go.Figure(
                go.Bar(
                    x=[str(i) for i in grp.index[:8]],
                    y=[safe_float(v, 2) for v in grp["mean"].values[:8]],
                    marker_color=[_TEAL if idx == 0 else _BLUE for idx in range(min(8, len(grp)))],
                    text=[fmt_num(v, 1) for v in grp["mean"].values[:8]],
                    textposition="auto",
                )
            )
            chart_fig = _layout(fig, f"Average {sales_col} by {seg_col} (Offer Targeting Opportunities)", x_title=seg_col, y_title=f"Avg {sales_col}")
            table_payload = {
                "headers": [seg_col, "Count", f"Total {sales_col}", f"Avg {sales_col}"],
                "rows": [[str(idx), f"{int(r['count']):,}", fmt_num(r["sum"], 2), fmt_num(r["mean"], 2)] for idx, r in grp.head(10).iterrows()],
            }

    # 2. Analyze Discount vs Sales/Profit tradeoff if discount column exists
    if disc_col and disc_col in df.columns:
        if pd.api.types.is_numeric_dtype(df[disc_col]) and sales_col and disc_col != sales_col:
            pair = df[[disc_col, sales_col]].apply(pd.to_numeric, errors="coerce").dropna()
            if len(pair) >= 5:
                r_ds = float(pair[disc_col].corr(pair[sales_col]))
                kpis.append({"label": f"r({disc_col[:8]}, {sales_col[:8]})", "value": f"{r_ds:.3f}"})
                insights.append(f"Correlation between **{disc_col}** and **{sales_col}** is **r = {r_ds:.3f}**.")
                if r_ds < 0.15:
                    offer_strategies.append(f"**Replace Flat Discounts with Loyalty/Threshold Perks:** Since **{disc_col}** shows weak linear lift on **{sales_col}** (r={r_ds:.3f}), test **minimum-spend rewards** (e.g., free shipping or bonus points above {fmt_num(pair[sales_col].median(), 0)}), cashback vouchers for repeat visits, or tiered volume discounts that lift basket size without eroding unit profit.")
                else:
                    offer_strategies.append(f"**Targeted Tiered Discounts:** Because **{disc_col}** aligns with higher **{sales_col}** (r={r_ds:.3f}), cap deep markdowns and run A/B tests with small step-up tiers (5%–15%) tied to basket value.")
        elif sales_col:
            # Categorical discount usage (e.g., Yes/No or High/Medium/Low)
            d_grp = df[[disc_col, sales_col]].copy()
            d_grp[sales_col] = pd.to_numeric(d_grp[sales_col], errors="coerce")
            d_grp = d_grp.dropna().groupby(disc_col)[sales_col].agg(["count", "mean"]).sort_values("mean", ascending=False)
            if len(d_grp) >= 2:
                best_d, worst_d = str(d_grp.index[0]), str(d_grp.index[-1])
                insights.append(f"By **{disc_col}**, group **'{best_d}'** averages **{fmt_num(d_grp.iloc[0]['mean'], 2)}** in **{sales_col}** vs **'{worst_d}'** at **{fmt_num(d_grp.iloc[-1]['mean'], 2)}**.")
                offer_strategies.append(f"**Non-Discount Value Offers:** Focus discounts strictly on price-sensitive cohorts rather than blanket promos. Use **loyalty points, BOGO bundles, free shipping thresholds, flash VIP early access, and referral credits** to protect profit margins while boosting repeat sales.")
    else:
        offer_strategies.append("**Margin-Protecting Offer Mix:** Use **minimum-order free shipping / gift thresholds, product bundles, tiered loyalty rewards, and referral credits** instead of flat percentage cuts — these increase Average Order Value (AOV) and repeat purchase rate while preserving gross profit.")

    # 3. Profit insight if available
    if profit_col and disc_col and pd.api.types.is_numeric_dtype(df[disc_col]):
        p_pair = df[[disc_col, profit_col]].apply(pd.to_numeric, errors="coerce").dropna()
        if len(p_pair) >= 5:
            rp = float(p_pair[disc_col].corr(p_pair[profit_col]))
            insights.append(f"**{disc_col}** vs **{profit_col}** correlation is **r = {rp:.3f}**" + (" — higher discounts erode profit margins!" if rp < -0.2 else "."))

    # 4. High-value income/spend segment offer
    if income_col and income_col != sales_col:
        inc_s = pd.to_numeric(df[income_col], errors="coerce").dropna()
        if len(inc_s):
            p75 = float(inc_s.quantile(0.75))
            offer_strategies.append(f"**Premium / VIP Tier:** Top 25% of records have **{income_col} ≥ {fmt_num(p75, 0)}** — target them with exclusive VIP bundles, early-access launches, or membership perks (high margin, zero discounting needed).")

    # 5. Slow-month seasonal promo if date exists
    if date_col and sales_col:
        ts_df = df[[date_col, sales_col]].copy()
        ts_df[date_col] = pd.to_datetime(ts_df[date_col], errors="coerce", format="mixed")
        ts_df[sales_col] = pd.to_numeric(ts_df[sales_col], errors="coerce")
        ts_df = ts_df.dropna()
        if len(ts_df) >= 6:
            monthly = ts_df.set_index(date_col)[sales_col].resample("MS").sum()
            if len(monthly) >= 2:
                peak_m = monthly.idxmax().strftime("%Y-%m")
                slow_m = monthly.idxmin().strftime("%Y-%m")
                insights.append(f"Peak month is **{peak_m}** ({fmt_num(monthly.max(), 2)}) and slowest month is **{slow_m}** ({fmt_num(monthly.min(), 2)}).")
                offer_strategies.append(f"**Seasonal Timing:** Reserve promotional offers for slower periods like **{slow_m}**; hold full-price margins during peak demand like **{peak_m}**.")

    if not insights:
        insights.append(f"Analyzed {len(df):,} rows across {len(df.columns)} columns ({', '.join(df.columns[:6])}).")

    direct_answer = (
        "Based on your dataset, the best profit-safe offers to increase sales are: "
        + " | ".join([s.split(":**")[0].replace("**", "") for s in offer_strategies[:3]])
        + ". "
        + (insights[0].replace("**", "") if insights else "")
    )
    interpretation = " ".join(insights)
    business_rec = "\n".join(f"• {s}" for s in offer_strategies[:4])

    return {
        "method_info": StatisticalMethodInfo(
            category="business_advisory",
            method_name="Multi-Dimensional Opportunity & Strategy Analysis",
            formula="Segment Lift + Correlation Diagnostics + Margin-Safe Offer Framing",
            probability_kind="not_applicable",
            assumptions=[
                "Recommendations are grounded in observed patterns in your uploaded dataset.",
                "Always validate promotional offers with a controlled A/B test measuring BOTH revenue and net profit.",
            ],
            assumption_checks=[],
        ),
        "calculation": CalculationDetails(
            sample_size=len(df),
            total_rows_in_dataset=len(df),
            missing_excluded=0,
            unit_of_analysis="dataset overview",
            formula_substituted=f"Evaluated {len(nums)} numeric and {len(cats)} categorical dimensions across {len(df):,} rows.",
            steps=insights + [f"Note: Connect an OpenAI or Gemini API key in Settings for even richer free-form AI strategy Q&A."],
            raw_metrics={"insights": insights, "strategies": offer_strategies, "n": len(df)},
        ),
        "result": ResultSummary(
            headline_value=f"{len(offer_strategies)} Data-Backed Offer Strategies",
            key_metrics=kpis[:5],
            decision="Evidence-based recommendation generated from your uploaded dataset.",
            validation_notes=["Test recommended offers in a small A/B experiment before full rollout."],
        ),
        "visualization": VisualizationPayload(
            chart_type="bar" if chart_fig else "none",
            title=f"Opportunity Breakdown ({seg_col})" if seg_col else "Dataset Overview",
            plotly_figure=chart_fig,
            table=table_payload,
        ),
        "facts": {
            "kind": "business_advisory",
            "direct_answer": direct_answer,
            "interpretation": interpretation,
            "business_recommendation": business_rec,
            "n": len(df),
        },
        "limitations": [],
    }
