"""Automatic BI dashboard generator for any uploaded dataset."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from .models import DatasetProfile
from .validators import fmt_num, safe_float

_PALETTE = ["#2563eb", "#0d9488", "#d97706", "#7c3aed", "#dc2626", "#0891b2", "#65a30d", "#ec4899"]


def _style_fig(fig: go.Figure, title: str, x_title: str = "", y_title: str = "", height: int = 290) -> dict[str, Any]:
    fig.update_layout(
        title=dict(text=title, font=dict(size=13.5, color="#0f172a"), x=0.02),
        xaxis=dict(title=x_title, gridcolor="#e2e8f0", zerolinecolor="#cbd5e1"),
        yaxis=dict(title=y_title, gridcolor="#e2e8f0", zerolinecolor="#cbd5e1"),
        plot_bgcolor="#ffffff",
        paper_bgcolor="#ffffff",
        font=dict(family="Inter, system-ui, sans-serif", size=11.5, color="#334155"),
        margin=dict(l=48, r=20, t=44, b=42),
        height=height,
        showlegend=False,
    )
    return fig.to_plotly_json()


def _pick_preferred(cols: list[str], keywords: tuple[str, ...]) -> str | None:
    for kw in keywords:
        for c in cols:
            if kw in c.lower():
                return c
    return cols[0] if cols else None


def build_dataset_dashboard(df: pd.DataFrame, profile: DatasetProfile) -> dict[str, Any]:
    """Build KPIs and up to 4 interactive Plotly charts strictly from the uploaded dataset."""
    nums = profile.numeric_columns
    cats = profile.categorical_columns
    bools = profile.boolean_columns
    dts = profile.datetime_columns

    primary_num = _pick_preferred(nums, ("sales", "revenue", "amount", "turnover", "spend", "value", "total", "price", "income"))
    secondary_num = _pick_preferred(
        [c for c in nums if c != primary_num],
        ("profit", "margin", "net_income", "cost", "quantity", "discount", "score", "salary"),
    )
    primary_cat = _pick_preferred(cats, ("product_category", "category", "department", "product", "segment", "service", "type", "channel"))
    secondary_cat = _pick_preferred(
        [c for c in cats if c != primary_cat],
        ("region", "branch", "country", "state", "city", "zone", "segment", "channel", "store"),
    )
    date_col = dts[0] if dts else None
    target_bool = _pick_preferred(bools, ("churn", "attrition", "converted", "retained", "active", "default", "discount_applied"))

    # ---------- 1. Executive KPIs ----------
    total_cells = max(profile.row_count * profile.column_count, 1)
    completeness_pct = (1.0 - profile.missing_cells / total_cells) * 100.0

    kpis: list[dict[str, str]] = [
        {"label": "Total Records", "value": f"{profile.row_count:,}", "sub": f"{profile.column_count} columns"},
        {"label": "Data Completeness", "value": f"{completeness_pct:.1f}%", "sub": f"{profile.missing_cells:,} missing cells"},
    ]

    if primary_num:
        s_num = pd.to_numeric(df[primary_num], errors="coerce").dropna()
        if len(s_num):
            kpis.append(
                {
                    "label": f"Total {primary_num}",
                    "value": fmt_num(s_num.sum(), 2),
                    "sub": f"Avg {fmt_num(s_num.mean(), 2)} / row",
                }
            )
    if secondary_num:
        s_sec = pd.to_numeric(df[secondary_num], errors="coerce").dropna()
        if len(s_sec):
            kpis.append(
                {
                    "label": f"Avg {secondary_num}",
                    "value": fmt_num(s_sec.mean(), 2),
                    "sub": f"Median {fmt_num(s_sec.median(), 2)}",
                }
            )
    if target_bool:
        raw_b = df[target_bool].dropna()
        if len(raw_b):
            if pd.api.types.is_numeric_dtype(raw_b):
                pos_mask = raw_b == raw_b.max()
                pos_label = f"{target_bool} = {raw_b.max()}"
            else:
                low_s = raw_b.astype(str).str.strip().str.lower()
                pos_tokens = {"yes", "true", "1", "churn", "churned", "active", "converted", "positive"}
                if low_s.isin(pos_tokens).any():
                    pos_mask = low_s.isin(pos_tokens)
                    pos_label = f"{target_bool} = Positive"
                else:
                    top_v = raw_b.value_counts().index[0]
                    pos_mask = raw_b == top_v
                    pos_label = f"{target_bool} = {top_v}"
            rate = float(pos_mask.mean() * 100.0)
            kpis.append({"label": f"{target_bool} Rate", "value": f"{rate:.1f}%", "sub": pos_label})
    elif primary_cat:
        kpis.append(
            {
                "label": f"Unique {primary_cat}",
                "value": f"{int(df[primary_cat].dropna().nunique()):,}",
                "sub": "Distinct groups",
            }
        )

    # ---------- 2. Auto-Generated Charts (up to 4) ----------
    charts: list[dict[str, Any]] = []

    # Chart 1: Monthly Time Series Trend (if date + numeric) OR Primary Numeric Histogram
    if date_col and primary_num:
        ts_df = df[[date_col, primary_num]].copy()
        ts_df[date_col] = pd.to_datetime(ts_df[date_col], errors="coerce")
        ts_df[primary_num] = pd.to_numeric(ts_df[primary_num], errors="coerce")
        ts_df = ts_df.dropna()
        if len(ts_df) >= 3:
            monthly = ts_df.set_index(date_col)[primary_num].resample("MS").sum()
            if len(monthly) >= 2:
                fig1 = go.Figure(
                    go.Scatter(
                        x=monthly.index.strftime("%Y-%m").tolist(),
                        y=monthly.values.tolist(),
                        mode="lines+markers",
                        fill="tozeroy",
                        fillcolor="rgba(37,99,235,0.10)",
                        line=dict(color=_PALETTE[0], width=2.5),
                        marker=dict(size=5),
                    )
                )
                charts.append(
                    {
                        "id": "trend",
                        "title": f"{primary_num} Trend Over Time",
                        "subtitle": f"Monthly sum across {len(monthly)} periods",
                        "plotly_figure": _style_fig(fig1, f"{primary_num} Trend (Monthly)", x_title=date_col, y_title=primary_num),
                    }
                )

    if len(charts) == 0 and primary_num:
        s_num = pd.to_numeric(df[primary_num], errors="coerce").dropna()
        if len(s_num):
            fig1 = go.Figure(go.Histogram(x=s_num.tolist(), nbinsx=min(30, max(8, int(np.sqrt(len(s_num))))), marker_color=_PALETTE[0], opacity=0.85))
            charts.append(
                {
                    "id": "dist_primary",
                    "title": f"Distribution of {primary_num}",
                    "subtitle": f"n = {len(s_num):,} valid observations",
                    "plotly_figure": _style_fig(fig1, f"Distribution of {primary_num}", x_title=primary_num, y_title="Count"),
                }
            )

    # Chart 2: Top Categories Bar Chart
    if primary_cat:
        if primary_num:
            grp = (
                df[[primary_cat, primary_num]]
                .assign(**{primary_num: pd.to_numeric(df[primary_num], errors="coerce")})
                .dropna()
                .groupby(primary_cat)[primary_num]
                .sum()
                .sort_values(ascending=False)
                .head(8)
            )
            title2 = f"Total {primary_num} by {primary_cat}"
            y2 = primary_num
        else:
            grp = df[primary_cat].dropna().astype(str).value_counts().head(8)
            title2 = f"Record Count by {primary_cat}"
            y2 = "Count"
        if len(grp):
            fig2 = go.Figure(
                go.Bar(
                    x=[str(k) for k in grp.index.tolist()],
                    y=[safe_float(v, 2) for v in grp.values.tolist()],
                    marker_color=[_PALETTE[i % len(_PALETTE)] for i in range(len(grp))],
                    text=[fmt_num(v, 1) for v in grp.values.tolist()],
                    textposition="auto",
                )
            )
            charts.append(
                {
                    "id": "cat_bar",
                    "title": title2,
                    "subtitle": f"Top {len(grp)} groups",
                    "plotly_figure": _style_fig(fig2, title2, x_title=primary_cat, y_title=y2),
                }
            )

    # Chart 3: Secondary Category / Binary Donut OR Numeric vs Numeric Scatter
    if secondary_cat:
        vc = df[secondary_cat].dropna().astype(str).value_counts().head(6)
        if len(vc) >= 2:
            fig3 = go.Figure(
                go.Pie(
                    labels=[str(k) for k in vc.index.tolist()],
                    values=[int(v) for v in vc.values.tolist()],
                    hole=0.52,
                    marker=dict(colors=_PALETTE[: len(vc)]),
                    textinfo="label+percent",
                )
            )
            fig3.update_layout(
                title=dict(text=f"Share by {secondary_cat}", font=dict(size=13.5, color="#0f172a"), x=0.02),
                paper_bgcolor="#ffffff",
                font=dict(family="Inter, system-ui, sans-serif", size=11.5, color="#334155"),
                margin=dict(l=20, r=20, t=44, b=24),
                height=290,
                showlegend=False,
            )
            charts.append(
                {
                    "id": "cat_donut",
                    "title": f"Composition by {secondary_cat}",
                    "subtitle": "Share of dataset records",
                    "plotly_figure": fig3.to_plotly_json(),
                }
            )
    elif primary_num and secondary_num:
        pair = df[[primary_num, secondary_num]].apply(pd.to_numeric, errors="coerce").dropna()
        if len(pair) >= 3:
            sample_p = pair.sample(min(len(pair), 800), random_state=42)
            fig3 = go.Figure(
                go.Scatter(
                    x=sample_p[primary_num].tolist(),
                    y=sample_p[secondary_num].tolist(),
                    mode="markers",
                    marker=dict(color=_PALETTE[1], size=6, opacity=0.55),
                )
            )
            charts.append(
                {
                    "id": "scatter_preview",
                    "title": f"{primary_num} vs {secondary_num}",
                    "subtitle": f"Paired observations (n={len(pair):,})",
                    "plotly_figure": _style_fig(fig3, f"{primary_num} vs {secondary_num}", x_title=primary_num, y_title=secondary_num),
                }
            )

    # Chart 4: Correlation Heatmap (if >=2 numeric cols) OR Completeness Bar Chart
    if len(nums) >= 2:
        corr_cols = nums[:8]
        num_df = df[corr_cols].apply(pd.to_numeric, errors="coerce")
        num_df = num_df.loc[:, num_df.nunique(dropna=True) > 1]
        if num_df.shape[1] >= 2:
            corr = num_df.corr().round(2)
            c_names = corr.columns.tolist()
            fig4 = go.Figure(
                go.Heatmap(
                    z=corr.values.tolist(),
                    x=c_names,
                    y=c_names,
                    zmin=-1,
                    zmax=1,
                    colorscale="RdBu_r",
                    text=corr.values.tolist(),
                    texttemplate="%{text:.2f}",
                    showscale=False,
                )
            )
            charts.append(
                {
                    "id": "corr_heatmap",
                    "title": "Numeric Correlations Overview",
                    "subtitle": "Pearson r across key measures",
                    "plotly_figure": _style_fig(fig4, "Correlation Matrix", height=290),
                }
            )
    else:
        comp_labels = [c.name for c in profile.columns[:10]]
        comp_vals = [round(100.0 - c.missing_pct, 1) for c in profile.columns[:10]]
        fig4 = go.Figure(go.Bar(x=comp_labels, y=comp_vals, marker_color=_PALETTE[1], text=[f"{v}%" for v in comp_vals], textposition="auto"))
        charts.append(
            {
                "id": "completeness",
                "title": "Column Completeness (%)",
                "subtitle": "Share of non-missing values",
                "plotly_figure": _style_fig(fig4, "Column Completeness (%)", y_title="Complete %"),
            }
        )

    return {
        "dataset_id": profile.dataset_id,
        "filename": profile.filename,
        "is_sample": profile.is_sample,
        "active_sheet": profile.active_sheet,
        "row_count": profile.row_count,
        "column_count": profile.column_count,
        "kpis": kpis[:5],
        "charts": charts[:4],
        "quality_notes": profile.data_quality_notes,
        "scenario_suggestions": profile.scenario_suggestions,
    }
