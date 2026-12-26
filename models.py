"""Pydantic schemas for datasets, analysis plans, and structured 7-part responses."""

from __future__ import annotations

from typing import Any, Literal
from pydantic import BaseModel, Field

CategoryType = Literal[
    "descriptive_statistics",
    "probability_analysis",
    "statistical_inference",
    "predictive_analytics",
    "exploratory_qa",
    "business_advisory",
    "data_limitation",
]

ProbabilityKind = Literal[
    "not_applicable",
    "empirical_actual",
    "theoretical_distribution",
    "ml_predicted",
]


class ColumnProfile(BaseModel):
    name: str
    dtype: str
    semantic_type: Literal["numeric", "categorical", "datetime", "boolean", "id"]
    non_null_count: int
    missing_count: int
    missing_pct: float
    unique_count: int
    sample_values: list[Any] = Field(default_factory=list)
    summary: dict[str, Any] = Field(default_factory=dict)


class DatasetProfile(BaseModel):
    dataset_id: str
    filename: str
    row_count: int
    column_count: int
    duplicate_rows: int
    missing_cells: int = 0
    is_sample: bool = False
    active_sheet: str | None = None
    sheet_names: list[str] = Field(default_factory=list)
    data_quality_notes: list[str] = Field(default_factory=list)
    columns: list[ColumnProfile]
    numeric_columns: list[str]
    categorical_columns: list[str]
    datetime_columns: list[str]
    boolean_columns: list[str]
    preview_rows: list[dict[str, Any]]
    scenario_suggestions: list[dict[str, str]] = Field(default_factory=list)


class AnalysisPlan(BaseModel):
    category: CategoryType
    method: str
    intent_summary: str
    required_columns: list[str] = Field(default_factory=list)
    params: dict[str, Any] = Field(default_factory=dict)
    planner_source: Literal["openai", "rule_engine"] = "rule_engine"
    confidence: float = 0.85


class VisualizationPayload(BaseModel):
    chart_type: str = "none"
    title: str = ""
    plotly_figure: dict[str, Any] | None = None
    table: dict[str, Any] | None = None


class StatisticalMethodInfo(BaseModel):
    category: CategoryType
    method_name: str
    formula: str
    probability_kind: ProbabilityKind = "not_applicable"
    assumptions: list[str] = Field(default_factory=list)
    assumption_checks: list[dict[str, Any]] = Field(default_factory=list)


class CalculationDetails(BaseModel):
    sample_size: int
    total_rows_in_dataset: int
    missing_excluded: int = 0
    unit_of_analysis: str = "row"
    formula_substituted: str
    steps: list[str] = Field(default_factory=list)
    raw_metrics: dict[str, Any] = Field(default_factory=dict)


class ResultSummary(BaseModel):
    headline_value: str
    percentage: str | None = None
    key_metrics: list[dict[str, Any]] = Field(default_factory=list)
    decision: str | None = None
    risk_category: str | None = None
    validation_notes: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class ChatResponse(BaseModel):
    query: str
    dataset_id: str
    conversation_id: str | None = None
    planner_source: Literal["openai", "rule_engine"]
    explainer_source: Literal["openai", "template_engine"]
    direct_answer: str
    statistical_method: StatisticalMethodInfo
    calculation: CalculationDetails
    result: ResultSummary
    visualization: VisualizationPayload
    interpretation: str
    business_recommendation: str
    limitations: list[str] = Field(default_factory=list)
    follow_up_questions: list[str] = Field(default_factory=list)


class ChatRequest(BaseModel):
    dataset_id: str
    question: str
    conversation_id: str | None = None
    alpha: float = Field(default=0.05, gt=0.0001, lt=0.5)
    customer_features: dict[str, Any] | None = None


class RegisterRequest(BaseModel):
    name: str
    email: str
    password: str


class LoginRequest(BaseModel):
    email: str
    password: str


class SettingsUpdateRequest(BaseModel):
    provider: str | None = None
    api_key: str | None = None
    model: str | None = None
    base_url: str | None = None
    openai_api_key: str | None = None
    openai_model: str | None = None


class StatusResponse(BaseModel):
    status: str
    openai_configured: bool
    openai_model: str
    ai_provider: str = "none"
    ai_configured: bool = False
    ai_model: str = "gpt-4o-mini"
    default_alpha: float
    loaded_datasets: int
    available_libraries: dict[str, bool]
