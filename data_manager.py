"""Dataset ingestion, storage, profiling, sample data generation, and smart matching."""

from __future__ import annotations

import io
import re
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config import SAMPLE_DATA_PATH
from .models import ColumnProfile, DatasetProfile
from .validators import safe_float


def generate_sample_retail_dataset(output_path: Path = SAMPLE_DATA_PATH, seed: int = 42) -> pd.DataFrame:
    """Create a realistic retail/SaaS hybrid business dataset supporting every scenario."""
    rng = np.random.default_rng(seed)
    n = 1200

    # Unique customers (1 row per customer-level record so customer probability & churn are exact)
    customer_ids = [f"CUST-{10001 + i}" for i in range(n)]

    # Dates spread over 24 months (2025-01 to 2026-12) for forecasting & trend analysis
    start = pd.Timestamp("2025-01-01")
    day_offsets = rng.integers(0, 720, size=n)
    order_dates = start + pd.to_timedelta(day_offsets, unit="D")
    month_idx = ((order_dates.year - 2025) * 12 + order_dates.month - 1).to_numpy()

    regions = rng.choice(["North", "South", "East", "West"], size=n, p=[0.26, 0.25, 0.24, 0.25])
    segments = rng.choice(["Consumer", "Corporate", "Home Office"], size=n, p=[0.52, 0.30, 0.18])
    channels = rng.choice(["Organic", "Paid Search", "Email", "Social", "Referral"], size=n, p=[0.28, 0.24, 0.18, 0.16, 0.14])
    payments = rng.choice(["Credit Card", "Debit Card", "UPI / Digital Wallet", "Net Banking"], size=n, p=[0.42, 0.24, 0.23, 0.11])

    # Conditional probability structure: Electronics higher in South (~40%) vs other regions (~24-28%)
    categories = []
    for r in regions:
        if r == "South":
            probs = [0.40, 0.20, 0.18, 0.12, 0.10]
        elif r == "North":
            probs = [0.27, 0.26, 0.21, 0.14, 0.12]
        elif r == "East":
            probs = [0.24, 0.28, 0.22, 0.15, 0.11]
        else:
            probs = [0.29, 0.23, 0.20, 0.16, 0.12]
        categories.append(rng.choice(["Electronics", "Clothing", "Home & Kitchen", "Furniture", "Beauty"], p=probs))
    categories = np.array(categories)

    # Discount policy: ~48% receive a discount
    has_discount = rng.random(n) < 0.48
    discount_vals = np.where(
        has_discount,
        rng.choice([0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35], size=n, p=[0.18, 0.24, 0.20, 0.16, 0.11, 0.07, 0.04]),
        0.0,
    )
    discount_applied = np.where(has_discount, "Yes", "No")

    # Base prices by category
    base_price_map = {
        "Electronics": 480.0,
        "Furniture": 390.0,
        "Home & Kitchen": 185.0,
        "Clothing": 115.0,
        "Beauty": 75.0,
    }
    cost_ratio_map = {
        "Electronics": 0.68,
        "Furniture": 0.65,
        "Home & Kitchen": 0.60,
        "Clothing": 0.54,
        "Beauty": 0.48,
    }
    base_prices = np.array([base_price_map[c] for c in categories])
    cost_ratios = np.array([cost_ratio_map[c] for c in categories])

    quantity = rng.integers(1, 6, size=n) + (has_discount & (rng.random(n) < 0.55)).astype(int)
    seasonal_factor = 1.0 + 0.018 * month_idx + 0.10 * np.sin(2 * np.pi * month_idx / 12.0)
    segment_factor = np.where(segments == "Corporate", 1.32, np.where(segments == "Home Office", 1.12, 1.0))

    # Sales uplift when discounted + gentle upward trend over time
    discount_sales_lift = 1.0 + np.where(has_discount, 0.20 + 0.55 * discount_vals, 0.0)
    unit_list_price = base_prices * rng.normal(1.0, 0.15, size=n).clip(0.65, 1.55)
    gross_sales = unit_list_price * quantity * segment_factor * seasonal_factor * discount_sales_lift * (1.0 - 0.18 * discount_vals)
    sales = np.round(np.clip(gross_sales, 25.0, 12000.0), 2)

    # Profit shrinks meaningfully as Discount rises (clear negative correlation r ≈ -0.55 to -0.65)
    unit_cost = unit_list_price * cost_ratios * rng.normal(1.0, 0.05, size=n).clip(0.88, 1.12)
    revenue_net = unit_list_price * quantity * (1.0 - 1.35 * discount_vals)
    raw_profit = (revenue_net - unit_cost * quantity) * segment_factor + rng.normal(0, 35, size=n)
    profit = np.round(raw_profit - 650.0 * discount_vals, 2)

    # Customer relationship & churn drivers
    tenure_months = np.clip(rng.gamma(shape=3.0, scale=7.5, size=n).astype(int), 1, 72)
    monthly_spend = np.round(np.clip(sales / rng.uniform(1.8, 4.2, size=n) + rng.normal(0, 20, size=n), 20.0, 2500.0), 2)
    support_tickets = np.clip(rng.poisson(lam=1.9, size=n), 0, 10)
    recency_days = np.clip(rng.exponential(scale=38, size=n).astype(int), 1, 180)
    satisfaction = np.round(
        np.clip(4.25 - 0.28 * support_tickets - 0.008 * recency_days + rng.normal(0, 0.55, size=n), 1.0, 5.0),
        1,
    )

    # Logistic churn model (realistic ground truth)
    logit = (
        -1.35
        + 0.032 * recency_days
        + 0.42 * support_tickets
        - 0.055 * tenure_months
        - 0.58 * satisfaction
        + 0.95 * (discount_vals > 0.20).astype(float)
        - 0.0008 * monthly_spend
        + np.where(segments == "Consumer", 0.22, -0.15)
    )
    churn_prob_true = 1.0 / (1.0 + np.exp(-logit))
    churned = (rng.random(n) < churn_prob_true).astype(int)

    df = pd.DataFrame(
        {
            "Customer_ID": customer_ids,
            "Order_Date": order_dates.strftime("%Y-%m-%d"),
            "Region": regions,
            "Product_Category": categories,
            "Customer_Segment": segments,
            "Marketing_Channel": channels,
            "Payment_Method": payments,
            "Discount": discount_vals,
            "Discount_Applied": discount_applied,
            "Quantity": quantity,
            "Sales": sales,
            "Profit": profit,
            "Tenure_Months": tenure_months,
            "Monthly_Spend": monthly_spend,
            "Support_Tickets": support_tickets,
            "Recency_Days": recency_days,
            "Customer_Satisfaction": satisfaction,
            "Churned": churned,
        }
    )

    # Inject a small realistic number of missing values (~1%) so missing-value tracking is demonstrated honestly
    miss_idx_sat = rng.choice(n, size=10, replace=False)
    miss_idx_prof = rng.choice(n, size=6, replace=False)
    df.loc[miss_idx_sat, "Customer_Satisfaction"] = np.nan
    df.loc[miss_idx_prof, "Profit"] = np.nan

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    return df


def _infer_semantic_type(name: str, series: pd.Series) -> str:
    lower = name.lower()
    non_null = series.dropna()
    nunique = int(non_null.nunique()) if len(non_null) else 0

    if pd.api.types.is_bool_dtype(series):
        return "boolean"

    if pd.api.types.is_datetime64_any_dtype(series):
        return "datetime"

    # Attempt date parse for object columns with date-like names or patterns
    if pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series):
        if any(k in lower for k in ("date", "time", "month", "timestamp", "created", "updated")):
            parsed = pd.to_datetime(non_null.head(100), errors="coerce", format="mixed")
            if parsed.notna().mean() > 0.75:
                return "datetime"

    if pd.api.types.is_numeric_dtype(series):
        if nunique == 2 and set(non_null.unique()).issubset({0, 1, 0.0, 1.0}):
            return "boolean"
        if re.search(r"(^id$|_id$|customer_id|order_id|user_id|uuid|code)", lower) and nunique > 0.9 * max(len(non_null), 1):
            return "id"
        return "numeric"

    if re.search(r"(^id$|_id$|customer_id|order_id|user_id|uuid)", lower) and nunique > 0.85 * max(len(non_null), 1):
        return "id"

    if nunique == 2:
        return "boolean"

    return "categorical"


def _try_clean_numeric_column(series: pd.Series) -> pd.Series:
    """Safely parse currency/comma/percentage strings into floats when >=85% match."""
    if not (pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series)):
        return series
    non_null = series.dropna().astype(str).str.strip()
    if len(non_null) == 0:
        return series
    # Quick pattern check: optional sign, optional currency symbol, digits/commas/decimals, optional %
    sample = non_null.head(200)
    pattern = re.compile(r"^-?\s*[$€£₹¥]?\s*\d{1,3}(?:,\d{3})*(?:\.\d+)?\s*%?$|^-?\s*[$€£₹¥]?\s*\d+(?:\.\d+)?\s*%?$")
    if sample.map(lambda v: bool(pattern.match(v))).mean() < 0.85:
        return series
    cleaned = non_null.str.replace(r"[$€£₹¥,\s]", "", regex=True)
    is_pct = cleaned.str.endswith("%").mean() > 0.85
    cleaned = cleaned.str.rstrip("%")
    numeric = pd.to_numeric(series.astype(str).str.strip().str.replace(r"[$€£₹¥,\s%]", "", regex=True), errors="coerce")
    if numeric.notna().mean() < 0.85 * (len(non_null) / max(len(series), 1)):
        return series
    if is_pct:
        numeric = numeric / 100.0
    return numeric


def _top_category_value(df: pd.DataFrame, col: str, rank: int = 0) -> str | None:
    if col not in df.columns:
        return None
    vc = df[col].dropna().astype(str).value_counts()
    if len(vc) <= rank:
        return None
    return str(vc.index[rank])


def _build_scenario_suggestions(profile: DatasetProfile, df: pd.DataFrame) -> list[dict[str, str]]:
    """Generate tailored scenario prompts using the ACTUAL columns and values in the uploaded dataset."""
    suggestions: list[dict[str, str]] = []
    cols_lower = {c.name.lower(): c.name for c in profile.columns}

    def find_col(allowed: list[str] | None, *keywords: str) -> str | None:
        pool = allowed if allowed is not None else list(cols_lower.values())
        pool_map = {c.lower(): c for c in pool}
        for kw in keywords:
            for lc, orig in pool_map.items():
                if kw in lc:
                    return orig
        return None

    nums = profile.numeric_columns
    cats = profile.categorical_columns
    bools = profile.boolean_columns
    cat_or_bool = cats + bools

    cat_col = find_col(cats, "product_category", "category", "product", "item", "service", "department", "segment", "type", "channel") or (cats[0] if cats else None)
    reg_col = find_col(cats, "region", "zone", "area", "country", "state", "city", "branch", "location", "territory", "store")
    if reg_col == cat_col:
        reg_col = next((c for c in cats if c != cat_col), None)
    if not reg_col and len(cats) >= 2:
        reg_col = next((c for c in cats if c != cat_col), None)

    disc_col = find_col(nums + bools + cats, "discount", "promo", "coupon", "offer")
    profit_col = find_col(nums, "profit", "margin", "net_income", "ebitda", "earnings", "gain")
    sales_col = find_col(nums, "sales", "revenue", "amount", "turnover", "spend", "price", "income", "value", "total") or (nums[0] if nums else None)
    churn_col = find_col(bools + cats, "churn", "attrition", "retained", "cancel", "default", "closed", "converted", "status")
    date_col = profile.datetime_columns[0] if profile.datetime_columns else None

    # 1. Basic Probability using an actual category value from this dataset
    if cat_col:
        top_cat = _top_category_value(df, cat_col, 0)
        if top_cat:
            suggestions.append(
                {
                    "label": "Basic Probability",
                    "question": f"What is the probability that a record belongs to {top_cat} in {cat_col}?",
                }
            )

    # 2. Conditional Probability using two actual values from two real columns
    if cat_col and reg_col:
        top_cat = _top_category_value(df, cat_col, 0)
        top_reg = _top_category_value(df, reg_col, 0)
        if top_cat and top_reg:
            suggestions.append(
                {
                    "label": "Conditional Probability",
                    "question": f"What is the probability of {top_cat} given that {reg_col} is {top_reg}?",
                }
            )

    # 3. Correlation between two actual numeric columns
    corr_x = disc_col if (disc_col in nums) else (nums[0] if len(nums) >= 2 else None)
    corr_y = profit_col if (profit_col and profit_col != corr_x) else (sales_col if (sales_col and sales_col != corr_x) else (next((c for c in nums if c != corr_x), None)))
    if corr_x and corr_y:
        suggestions.append(
            {
                "label": "Correlation Analysis",
                "question": f"Is there a relationship between {corr_x} and {corr_y}?",
            }
        )

    # 4. Hypothesis test (t-test if binary group exists, else ANOVA)
    if disc_col and sales_col and disc_col != sales_col:
        suggestions.append(
            {
                "label": "Hypothesis Test (T-Test)",
                "question": f"Does {disc_col} significantly increase {sales_col}?",
            }
        )
    elif bools and sales_col:
        suggestions.append(
            {
                "label": "Hypothesis Test (T-Test)",
                "question": f"Is there a significant difference in {sales_col} by {bools[0]}?",
            }
        )

    # 5. Churn / Binary Classification Probability
    if churn_col and any(k in churn_col.lower() for k in ("churn", "attrition", "cancel", "default", "retained", "converted")):
        suggestions.append(
            {
                "label": "Churn Prediction + SHAP",
                "question": f"What is the probability of {churn_col} and which features drive it?",
            }
        )

    # 6. ANOVA across a real multi-category column
    if reg_col and sales_col:
        suggestions.append(
            {
                "label": "ANOVA Across Groups",
                "question": f"Is there a statistically significant difference in {sales_col} across {reg_col}?",
            }
        )
    elif cat_col and sales_col:
        suggestions.append(
            {
                "label": "Group Comparison",
                "question": f"Compare {sales_col} across {cat_col} using ANOVA.",
            }
        )

    # 7. Time-series Forecast if a date column exists
    if date_col and sales_col:
        suggestions.append(
            {
                "label": "Forecast & Trend",
                "question": f"Forecast {sales_col} for the next 6 months and analyze the trend.",
            }
        )

    # 8. Descriptive statistics & Chi-square fallbacks for any business dataset
    if sales_col and len(suggestions) < 6:
        suggestions.append(
            {
                "label": "Descriptive Stats",
                "question": f"Calculate mean, median, mode, variance, std deviation, and quartiles for {sales_col}.",
            }
        )
    if len(cat_or_bool) >= 2 and len(suggestions) < 6:
        suggestions.append(
            {
                "label": "Chi-Square Independence",
                "question": f"Are {cat_or_bool[0]} and {cat_or_bool[1]} independent using a chi-square test?",
            }
        )
    if len(nums) >= 2 and len(suggestions) < 6:
        suggestions.append(
            {
                "label": "Correlation Matrix",
                "question": "Show me the full correlation matrix heatmap.",
            }
        )

    return suggestions[:7]


def _read_delimited_auto(raw_bytes: bytes, force_tab: bool = False) -> pd.DataFrame:
    """Read CSV/TSV with resilient encoding and delimiter detection."""
    encodings = ("utf-8-sig", "utf-8", "cp1252", "latin1")
    last_err: Exception | None = None
    for enc in encodings:
        buf = io.BytesIO(raw_bytes)
        try:
            if force_tab:
                return pd.read_csv(buf, sep="\t", encoding=enc)
            df = pd.read_csv(buf, encoding=enc)
            # If only 1 column came back and it contains semicolons/tabs/pipes, retry with sniffer
            if len(df.columns) == 1 and any(d in str(df.columns[0]) for d in (";", "\t", "|")):
                buf.seek(0)
                df = pd.read_csv(buf, sep=None, engine="python", encoding=enc)
            return df
        except UnicodeDecodeError as exc:
            last_err = exc
            continue
        except Exception as exc:
            last_err = exc
            try:
                buf.seek(0)
                return pd.read_csv(buf, sep=None, engine="python", encoding=enc)
            except Exception as inner:
                last_err = inner
                continue
    raise ValueError(f"Could not parse CSV/TSV file: {last_err}")


class DataManager:
    """In-memory registry for uploaded datasets and their profiles."""

    def __init__(self) -> None:
        self._datasets: dict[str, pd.DataFrame] = {}
        self._profiles: dict[str, DatasetProfile] = {}
        self._raw_excel: dict[str, tuple[str, bytes]] = {}
        self._load_default_sample()

    def _load_default_sample(self) -> None:
        if SAMPLE_DATA_PATH.exists():
            df = pd.read_csv(SAMPLE_DATA_PATH)
        else:
            df = generate_sample_retail_dataset(SAMPLE_DATA_PATH)
        self.register_dataframe(df, filename="sample_retail_data.csv", dataset_id="sample-retail", is_sample=True)

    def list_datasets(self) -> list[dict[str, Any]]:
        # Show user-uploaded datasets first, sample dataset last
        items = list(self._profiles.values())
        items.sort(key=lambda p: (1 if p.is_sample else 0, p.filename.lower()))
        return [
            {
                "dataset_id": p.dataset_id,
                "filename": p.filename,
                "row_count": p.row_count,
                "column_count": p.column_count,
                "is_sample": p.is_sample,
                "sheet_names": p.sheet_names,
                "active_sheet": p.active_sheet,
            }
            for p in items
        ]

    def get_df(self, dataset_id: str) -> pd.DataFrame:
        if dataset_id not in self._datasets:
            raise KeyError(f"Dataset '{dataset_id}' not found. Upload a dataset or load the sample dataset.")
        return self._datasets[dataset_id]

    def get_profile(self, dataset_id: str) -> DatasetProfile:
        if dataset_id not in self._profiles:
            raise KeyError(f"Dataset '{dataset_id}' not found.")
        return self._profiles[dataset_id]

    def delete_dataset(self, dataset_id: str) -> bool:
        if dataset_id == "sample-retail":
            return False
        removed = self._datasets.pop(dataset_id, None) is not None
        self._profiles.pop(dataset_id, None)
        self._raw_excel.pop(dataset_id, None)
        return removed

    def switch_excel_sheet(self, dataset_id: str, sheet_name: str) -> DatasetProfile:
        if dataset_id not in self._raw_excel:
            raise KeyError("This dataset is not an Excel workbook with cached sheets.")
        filename, raw_bytes = self._raw_excel[dataset_id]
        excel_file = pd.ExcelFile(io.BytesIO(raw_bytes))
        if sheet_name not in excel_file.sheet_names:
            raise ValueError(f"Sheet '{sheet_name}' not found. Available: {excel_file.sheet_names}")
        df = pd.read_excel(excel_file, sheet_name=sheet_name)
        if df.empty or len(df.columns) == 0:
            raise ValueError(f"Sheet '{sheet_name}' contains no rows or columns.")
        df.columns = [str(c).strip() for c in df.columns]
        return self.register_dataframe(
            df,
            filename=filename,
            dataset_id=dataset_id,
            is_sample=False,
            active_sheet=sheet_name,
            sheet_names=excel_file.sheet_names,
        )

    def load_upload(self, filename: str, raw_bytes: bytes, sheet_name: str | None = None) -> DatasetProfile:
        ext = Path(filename).suffix.lower()
        buf = io.BytesIO(raw_bytes)
        sheet_names: list[str] = []
        active_sheet: str | None = None

        if ext == ".csv":
            df = _read_delimited_auto(raw_bytes, force_tab=False)
        elif ext in (".tsv", ".txt"):
            df = _read_delimited_auto(raw_bytes, force_tab=True)
        elif ext in (".xlsx", ".xls"):
            excel_file = pd.ExcelFile(buf)
            sheet_names = list(excel_file.sheet_names)
            if sheet_name and sheet_name in sheet_names:
                active_sheet = sheet_name
            else:
                active_sheet = sheet_names[0]
            df = pd.read_excel(excel_file, sheet_name=active_sheet)
        elif ext == ".parquet":
            df = pd.read_parquet(buf)
        elif ext == ".json":
            df = pd.read_json(buf)
        else:
            raise ValueError(
                f"Unsupported file format '{ext}'. Please upload CSV, TSV, Excel (.xlsx/.xls), Parquet, or JSON."
            )

        # Drop completely empty rows & unnamed blank columns common in Excel exports
        df = df.dropna(how="all")
        df = df.loc[:, [not (str(c).startswith("Unnamed:") and df[c].isna().all()) for c in df.columns]]

        if df.empty or len(df.columns) == 0:
            raise ValueError("Uploaded file contains no rows or columns.")

        # Strip whitespace and clean duplicate/empty headers
        seen_names: dict[str, int] = {}
        cleaned_cols: list[str] = []
        for idx, c in enumerate(df.columns):
            base = str(c).strip() or f"Column_{idx + 1}"
            count = seen_names.get(base, 0)
            seen_names[base] = count + 1
            cleaned_cols.append(base if count == 0 else f"{base}_{count + 1}")
        df.columns = cleaned_cols

        dataset_id = f"ds-{uuid.uuid4().hex[:8]}"
        if sheet_names and len(sheet_names) > 1:
            self._raw_excel[dataset_id] = (filename, raw_bytes)

        return self.register_dataframe(
            df,
            filename=filename,
            dataset_id=dataset_id,
            is_sample=False,
            active_sheet=active_sheet,
            sheet_names=sheet_names,
        )

    def register_dataframe(
        self,
        df: pd.DataFrame,
        filename: str,
        dataset_id: str | None = None,
        is_sample: bool = False,
        active_sheet: str | None = None,
        sheet_names: list[str] | None = None,
    ) -> DatasetProfile:
        df = df.copy()
        ds_id = dataset_id or f"ds-{uuid.uuid4().hex[:8]}"
        row_count = int(len(df))
        duplicate_rows = int(df.duplicated().sum())

        # Clean messy currency/comma/percentage strings into real numeric columns
        for col in df.columns:
            df[col] = _try_clean_numeric_column(df[col])

        col_profiles: list[ColumnProfile] = []
        numeric_cols: list[str] = []
        cat_cols: list[str] = []
        dt_cols: list[str] = []
        bool_cols: list[str] = []
        missing_cells = int(df.isna().sum().sum())

        for col in df.columns:
            s = df[col]
            sem = _infer_semantic_type(col, s)
            if sem == "datetime" and not pd.api.types.is_datetime64_any_dtype(s):
                parsed = pd.to_datetime(s, errors="coerce", format="mixed")
                if parsed.notna().mean() > 0.7:
                    df[col] = parsed
                    s = df[col]

            non_null = int(s.notna().sum())
            missing = int(s.isna().sum())
            missing_pct = round((missing / row_count * 100.0) if row_count else 0.0, 2)
            unique_count = int(s.dropna().nunique())

            sample_vals: list[Any] = []
            for v in s.dropna().unique()[:5]:
                if isinstance(v, (pd.Timestamp,)):
                    sample_vals.append(v.strftime("%Y-%m-%d"))
                elif isinstance(v, (np.integer,)):
                    sample_vals.append(int(v))
                elif isinstance(v, (np.floating,)):
                    sample_vals.append(safe_float(v, 3))
                elif isinstance(v, (np.bool_,)):
                    sample_vals.append(bool(v))
                else:
                    sample_vals.append(str(v)[:60])

            summary: dict[str, Any] = {}
            if sem == "numeric":
                num = pd.to_numeric(s, errors="coerce").dropna()
                if len(num):
                    summary = {
                        "mean": safe_float(num.mean(), 3),
                        "median": safe_float(num.median(), 3),
                        "std": safe_float(num.std(ddof=1), 3) if len(num) > 1 else 0.0,
                        "min": safe_float(num.min(), 3),
                        "max": safe_float(num.max(), 3),
                    }
                numeric_cols.append(col)
            elif sem == "boolean":
                vc = s.dropna().value_counts().head(2).to_dict()
                summary = {"counts": {str(k): int(v) for k, v in vc.items()}}
                bool_cols.append(col)
            elif sem == "categorical":
                vc = s.dropna().value_counts().head(5).to_dict()
                summary = {"top_values": {str(k): int(v) for k, v in vc.items()}}
                cat_cols.append(col)
            elif sem == "datetime":
                valid_dt = pd.to_datetime(s, errors="coerce").dropna()
                if len(valid_dt):
                    summary = {
                        "min_date": valid_dt.min().strftime("%Y-%m-%d"),
                        "max_date": valid_dt.max().strftime("%Y-%m-%d"),
                    }
                dt_cols.append(col)

            col_profiles.append(
                ColumnProfile(
                    name=col,
                    dtype=str(s.dtype),
                    semantic_type=sem,  # type: ignore[arg-type]
                    non_null_count=non_null,
                    missing_count=missing,
                    missing_pct=missing_pct,
                    unique_count=unique_count,
                    sample_values=sample_vals,
                    summary=summary,
                )
            )

        # Build JSON-safe preview rows
        preview_df = df.head(10).copy()
        for col in dt_cols:
            if col in preview_df.columns:
                preview_df[col] = pd.to_datetime(preview_df[col], errors="coerce").dt.strftime("%Y-%m-%d")
        preview_rows = preview_df.where(pd.notna(preview_df), None).to_dict(orient="records")
        # Ensure numpy scalars are serialized cleanly
        clean_preview: list[dict[str, Any]] = []
        for row in preview_rows:
            clean_row: dict[str, Any] = {}
            for k, v in row.items():
                if isinstance(v, np.integer):
                    clean_row[k] = int(v)
                elif isinstance(v, np.floating):
                    clean_row[k] = safe_float(v, 4)
                elif isinstance(v, np.bool_):
                    clean_row[k] = bool(v)
                else:
                    clean_row[k] = v
            clean_preview.append(clean_row)

        quality_notes: list[str] = []
        if missing_cells > 0:
            high_miss = [f"{c.name} ({c.missing_pct:.0f}%)" for c in col_profiles if c.missing_pct >= 15]
            if high_miss:
                quality_notes.append(f"High missingness detected in: {', '.join(high_miss[:4])}. Affected rows are excluded from calculations.")
            else:
                quality_notes.append(f"{missing_cells:,} missing cells found; complete-case analysis is applied automatically per calculation.")
        else:
            quality_notes.append("No missing values detected across any column.")
        if duplicate_rows > 0:
            quality_notes.append(f"{duplicate_rows:,} duplicate rows detected — review before interpreting customer counts.")
        if row_count < 30:
            quality_notes.append(f"Small dataset (n={row_count}); hypothesis tests and ML models will show low-power warnings.")
        if not dt_cols:
            quality_notes.append("No date/time column detected — forecasting requires a date column.")

        profile = DatasetProfile(
            dataset_id=ds_id,
            filename=filename,
            row_count=row_count,
            column_count=int(len(df.columns)),
            duplicate_rows=duplicate_rows,
            missing_cells=missing_cells,
            is_sample=is_sample,
            active_sheet=active_sheet,
            sheet_names=sheet_names or [],
            data_quality_notes=quality_notes,
            columns=col_profiles,
            numeric_columns=numeric_cols,
            categorical_columns=cat_cols,
            datetime_columns=dt_cols,
            boolean_columns=bool_cols,
            preview_rows=clean_preview,
        )
        profile.scenario_suggestions = _build_scenario_suggestions(profile, df)

        self._datasets[ds_id] = df
        self._profiles[ds_id] = profile
        return profile

    def schema_summary_for_llm(self, dataset_id: str) -> dict[str, Any]:
        """Compact schema dictionary safe to pass to OpenAI for planning."""
        p = self.get_profile(dataset_id)
        cols = []
        for c in p.columns:
            cols.append(
                {
                    "name": c.name,
                    "semantic_type": c.semantic_type,
                    "missing_count": c.missing_count,
                    "unique_count": c.unique_count,
                    "sample_values": c.sample_values[:6],
                }
            )
        return {
            "filename": p.filename,
            "row_count": p.row_count,
            "numeric_columns": p.numeric_columns,
            "categorical_columns": p.categorical_columns,
            "boolean_columns": p.boolean_columns,
            "datetime_columns": p.datetime_columns,
            "columns": cols,
        }


# Singleton instance
data_manager = DataManager()
