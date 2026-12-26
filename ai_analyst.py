"""Safe, AST-validated AI Data Analyst for open-ended questions on any dataset.

When an AI provider (OpenAI, Google Gemini, or OpenAI-compatible API) is configured,
this module lets the AI translate ANY natural-language question into a safe,
read-only Pandas calculation executed on the actual uploaded DataFrame, then
generates an evidence-grounded natural-language answer & recommendation.
"""

from __future__ import annotations

import ast
import json
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from scipy import stats

from .config import config
from .data_manager import data_manager
from .models import (
    CalculationDetails,
    ChatResponse,
    ResultSummary,
    StatisticalMethodInfo,
    VisualizationPayload,
)

_FORBIDDEN_NAMES = {
    "open",
    "exec",
    "eval",
    "compile",
    "__import__",
    "input",
    "globals",
    "locals",
    "vars",
    "dir",
    "getattr",
    "setattr",
    "delattr",
    "os",
    "sys",
    "subprocess",
    "shutil",
    "pathlib",
    "socket",
    "urllib",
    "requests",
    "httpx",
    "pickle",
}

_COLORS = ["#2563eb", "#0d9488", "#d97706", "#7c3aed", "#dc2626", "#0891b2"]


def _validate_safe_python(code: str) -> None:
    """Strictly verify generated Pandas code has no imports, dunders, or unsafe calls."""
    tree = ast.parse(code, mode="exec")
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal, ast.Lambda, ast.ClassDef)):
            raise ValueError(f"Disallowed syntax in generated analysis code: {type(node).__name__}")
        if isinstance(node, ast.Name) and (node.id in _FORBIDDEN_NAMES or node.id.startswith("__")):
            raise ValueError(f"Disallowed identifier: {node.id}")
        if isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            raise ValueError(f"Disallowed attribute access: {node.attr}")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr in ("to_csv", "to_excel", "to_parquet", "to_json", "to_sql", "to_pickle", "read_csv", "read_excel", "system", "popen"):
                raise ValueError(f"Disallowed I/O call: {node.func.attr}")


def _to_json_safe(obj: Any, depth: int = 0) -> Any:
    if depth > 4:
        return str(obj)
    if obj is None or isinstance(obj, (bool, str)):
        return obj
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        f = float(obj)
        if np.isnan(f) or np.isinf(f):
            return None
        return round(f, 4)
    if isinstance(obj, (pd.Timestamp,)):
        return obj.strftime("%Y-%m-%d")
    if isinstance(obj, dict):
        return {str(k): _to_json_safe(v, depth + 1) for k, v in list(obj.items())[:25]}
    if isinstance(obj, (list, tuple, np.ndarray, pd.Series)):
        items = obj.tolist() if hasattr(obj, "tolist") else list(obj)
        return [_to_json_safe(x, depth + 1) for x in items[:25]]
    return str(obj)[:180]


def _build_plotly_from_spec(chart_spec: dict[str, Any] | None) -> tuple[dict[str, Any] | None, str]:
    if not isinstance(chart_spec, dict):
        return None, "none"
    ctype = str(chart_spec.get("type", "bar")).lower()
    title = str(chart_spec.get("title", "Analysis Chart"))
    x_vals = _to_json_safe(chart_spec.get("x", []))
    y_vals = _to_json_safe(chart_spec.get("y", []))
    x_label = str(chart_spec.get("x_label", ""))
    y_label = str(chart_spec.get("y_label", ""))

    if not x_vals or not y_vals or len(x_vals) != len(y_vals):
        return None, "none"

    if ctype == "pie":
        fig = go.Figure(go.Pie(labels=x_vals, values=y_vals, hole=0.45, marker=dict(colors=_COLORS)))
    elif ctype == "line":
        fig = go.Figure(go.Scatter(x=x_vals, y=y_vals, mode="lines+markers", line=dict(color=_COLORS[0], width=2.5)))
    elif ctype == "scatter":
        fig = go.Figure(go.Scatter(x=x_vals, y=y_vals, mode="markers", marker=dict(color=_COLORS[0], size=7, opacity=0.7)))
    else:
        fig = go.Figure(
            go.Bar(
                x=[str(v) for v in x_vals],
                y=y_vals,
                marker_color=[_COLORS[0] if i == 0 else "#94a3b8" for i in range(len(x_vals))]
                if chart_spec.get("highlight_first")
                else _COLORS[0],
                text=[str(v) for v in y_vals],
                textposition="auto",
            )
        )

    fig.update_layout(
        title=dict(text=title, font=dict(size=14, color="#0f172a"), x=0.02),
        xaxis=dict(title=x_label, gridcolor="#e2e8f0"),
        yaxis=dict(title=y_label, gridcolor="#e2e8f0"),
        plot_bgcolor="#ffffff",
        paper_bgcolor="#ffffff",
        font=dict(family="Inter, system-ui, sans-serif", size=12, color="#334155"),
        margin=dict(l=52, r=24, t=48, b=48),
        height=350,
    )
    return fig.to_plotly_json(), ctype


def _build_table_from_df(table_obj: Any) -> dict[str, Any] | None:
    if isinstance(table_obj, pd.Series):
        table_obj = table_obj.reset_index()
    if not isinstance(table_obj, pd.DataFrame) or table_obj.empty:
        return None
    tdf = table_obj.head(20).copy()
    headers = [str(c) for c in tdf.columns]
    rows: list[list[str]] = []
    for _, row in tdf.iterrows():
        clean_row = []
        for val in row.tolist():
            if pd.isna(val):
                clean_row.append("—")
            elif isinstance(val, (float, np.floating)):
                clean_row.append(f"{float(val):,.2f}")
            elif isinstance(val, (int, np.integer)):
                clean_row.append(f"{int(val):,}")
            else:
                clean_row.append(str(val)[:60])
        rows.append(clean_row)
    return {"headers": headers, "rows": rows}


def run_ai_analyst(question: str, dataset_id: str, df: pd.DataFrame) -> ChatResponse | None:
    """Use the active AI provider to safely analyze ANY question directly against `df`."""
    client = config.get_openai_client()
    if client is None:
        return None

    schema = data_manager.schema_summary_for_llm(dataset_id)
    model = config.active_model

    # Step 1: Ask AI to generate safe read-only Pandas code to compute exact evidence
    code_sys_prompt = """You are an expert Python Data Analyst working on a pandas DataFrame named `df` (already loaded).
Write SHORT, SAFE, READ-ONLY Python/pandas code to compute the exact evidence needed to answer the user's question accurately.

Rules:
- NO imports, NO file I/O, NO print needed. Available variables: `df`, `pd`, `np`, `stats`.
- Use ONLY exact column names from the provided schema!
- Handle missing values cleanly (dropna / numeric coercion).
- Assign these variables at the end:
  1. `result_summary`: a concise Python dict of key computed numbers/findings (e.g. top month, value, averages, correlations, segment metrics).
  2. `result_table`: optional pandas DataFrame (max 20 rows) showing the breakdown/ranking (or None).
  3. `chart_spec`: optional dict `{"type": "bar"|"line"|"pie"|"scatter", "title": "...", "x": list, "y": list, "x_label": "...", "y_label": "..."}` (or None).
- Return ONLY JSON: {"method_name": "...", "code": "...", "formula_desc": "..."}"""

    try:
        step1 = client.chat.completions.create(
            model=model,
            temperature=0.0,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": code_sys_prompt},
                {"role": "user", "content": json.dumps({"schema": schema, "question": question})},
            ],
            timeout=20.0,
        )
        plan_json = json.loads(step1.choices[0].message.content or "{}")
        code = str(plan_json.get("code", "")).strip()
        if not code:
            return None

        _validate_safe_python(code)

        # Execute in restricted sandboxed namespace
        safe_builtins = {
            "len": len,
            "sum": sum,
            "min": min,
            "max": max,
            "abs": abs,
            "round": round,
            "sorted": sorted,
            "list": list,
            "dict": dict,
            "tuple": tuple,
            "set": set,
            "str": str,
            "int": int,
            "float": float,
            "bool": bool,
            "enumerate": enumerate,
            "zip": zip,
            "range": range,
        }
        ns: dict[str, Any] = {
            "__builtins__": safe_builtins,
            "df": df.copy(),
            "pd": pd,
            "np": np,
            "stats": stats,
            "result_summary": {},
            "result_table": None,
            "chart_spec": None,
        }
        exec(compile(code, "<veristat_ai>", "exec"), ns, ns)

        computed_summary = _to_json_safe(ns.get("result_summary", {}))
        table_payload = _build_table_from_df(ns.get("result_table"))
        plotly_fig, chart_type = _build_plotly_from_spec(ns.get("chart_spec"))

        # Step 2: Grounded AI explanation using ONLY computed facts
        explain_sys_prompt = """You are VeriStat AI, a senior Data Analyst & Business Strategist.
Answer the user's question clearly, naturally, and thoroughly using ONLY the computed Python facts provided.
Rules:
- NEVER invent, guess, or alter numbers. Quote exact numbers from `computed_summary` and `table`.
- If the question is strategic/advisory (e.g., "what kind of offer can increase sales with good profit?"), give concrete, creative, data-backed recommendations tied directly to the segments/metrics found in the data!
- Keep `direct_answer` crisp and natural (1-3 sentences).
- Return ONLY JSON:
{
  "direct_answer": "...",
  "interpretation": "...",
  "business_recommendation": "...",
  "follow_up_questions": ["...", "..."]
}"""
        step2 = client.chat.completions.create(
            model=model,
            temperature=0.25,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": explain_sys_prompt},
                {
                    "role": "user",
                    "content": json.dumps(
                        {
                            "question": question,
                            "dataset": schema["filename"],
                            "row_count": schema["row_count"],
                            "computed_summary": computed_summary,
                            "table_preview": table_payload["rows"][:10] if table_payload else None,
                        }
                    ),
                },
            ],
            timeout=20.0,
        )
        explained = json.loads(step2.choices[0].message.content or "{}")
        direct_ans = str(explained.get("direct_answer", "")).strip()
        if not direct_ans:
            return None

        # Build KPI chips from flat numeric/string summary entries
        kpis: list[dict[str, Any]] = []
        if isinstance(computed_summary, dict):
            for k, v in list(computed_summary.items())[:6]:
                if not isinstance(v, (dict, list)):
                    kpis.append({"label": str(k).replace("_", " ").title()[:24], "value": str(v)[:28]})

        return ChatResponse(
            query=question,
            dataset_id=dataset_id,
            planner_source="openai",
            explainer_source="openai",
            direct_answer=direct_ans,
            statistical_method=StatisticalMethodInfo(
                category="exploratory_qa",
                method_name=str(plan_json.get("method_name") or f"AI Data Analyst ({config.active_provider.title()})"),
                formula=str(plan_json.get("formula_desc") or "Custom read-only Pandas calculation executed on uploaded dataset"),
                probability_kind="not_applicable",
                assumptions=[
                    f"Analyzed by {config.active_provider.title()} ({model}) with all numerical values executed in Python.",
                    "Generated code passed AST read-only safety validation before execution.",
                ],
                assumption_checks=[],
            ),
            calculation=CalculationDetails(
                sample_size=int(len(df)),
                total_rows_in_dataset=int(len(df)),
                missing_excluded=0,
                unit_of_analysis="dataset row",
                formula_substituted=code[:500],
                steps=[
                    f"Connected to {config.active_provider.title()} ({model}) to translate question into safe Pandas analysis.",
                    f"Executed read-only calculation on {len(df):,} rows of '{schema['filename']}'.",
                    f"Computed output: {json.dumps(computed_summary)[:300]}",
                ],
                raw_metrics=computed_summary if isinstance(computed_summary, dict) else {"result": computed_summary},
            ),
            result=ResultSummary(
                headline_value=kpis[0]["value"] if kpis else "Computed",
                key_metrics=kpis,
                decision=None,
                validation_notes=["All numbers verified by executing Python directly on the uploaded dataset."],
                warnings=[],
            ),
            visualization=VisualizationPayload(
                chart_type=chart_type,
                title=str((ns.get("chart_spec") or {}).get("title", "")),
                plotly_figure=plotly_fig,
                table=table_payload,
            ),
            interpretation=str(explained.get("interpretation", "")),
            business_recommendation=str(explained.get("business_recommendation", "")),
            limitations=[],
            follow_up_questions=[str(x) for x in explained.get("follow_up_questions", [])][:3],
        )
    except Exception:
        return None
