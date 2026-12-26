"""End-to-end tests verifying mathematical accuracy, all 5 scenarios, and FastAPI endpoints."""

from __future__ import annotations

import io
import math

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from scipy import stats

from backend.data_manager import data_manager
from backend.main import app

client = TestClient(app)


def _assert_seven_parts(body: dict) -> None:
    """Every statistical response must contain all 7 mandatory sections."""
    for key in (
        "direct_answer",
        "statistical_method",
        "calculation",
        "result",
        "visualization",
        "interpretation",
        "business_recommendation",
    ):
        assert key in body, f"Missing section: {key}"
    assert body["direct_answer"]
    assert body["interpretation"]
    assert body["business_recommendation"]
    assert body["calculation"]["total_rows_in_dataset"] > 0


def test_status_and_sample_dataset():
    r = client.get("/api/status")
    assert r.status_code == 200
    data = r.json()
    assert data["status"] == "ok"
    for lib in ("pandas", "numpy", "scipy", "statsmodels", "scikit_learn", "shap", "plotly"):
        assert data["available_libraries"][lib] is True

    ds = client.get("/api/datasets/sample-retail")
    assert ds.status_code == 200
    prof = ds.json()
    assert prof["row_count"] == 1200
    assert "Product_Category" in prof["categorical_columns"]
    assert "Churned" in prof["boolean_columns"]


def test_scenario_1_basic_probability_exact_math():
    df = data_manager.get_df("sample-retail")
    expected_p = (df["Product_Category"] == "Electronics").sum() / df["Customer_ID"].nunique()

    r = client.post(
        "/api/chat",
        json={
            "dataset_id": "sample-retail",
            "question": "What is the probability that a customer purchases an electronic product?",
        },
    )
    assert r.status_code == 200
    body = r.json()
    _assert_seven_parts(body)
    assert body["statistical_method"]["category"] == "probability_analysis"
    assert body["statistical_method"]["probability_kind"] == "empirical_actual"
    assert math.isclose(body["calculation"]["raw_metrics"]["probability"], expected_p, abs_tol=1e-5)
    assert body["calculation"]["sample_size"] == 1200


def test_scenario_2_conditional_probability_exact_math():
    df = data_manager.get_df("sample-retail")
    south = df[df["Region"] == "South"]
    expected_cond = (south["Product_Category"] == "Electronics").sum() / len(south)

    r = client.post(
        "/api/chat",
        json={
            "dataset_id": "sample-retail",
            "question": "What is the probability that a customer purchases Electronics given that they belong to the South region?",
        },
    )
    assert r.status_code == 200
    body = r.json()
    _assert_seven_parts(body)
    assert body["statistical_method"]["category"] == "probability_analysis"
    assert body["statistical_method"]["probability_kind"] == "empirical_actual"
    assert math.isclose(body["calculation"]["raw_metrics"]["p_a_given_b"], expected_cond, abs_tol=1e-5)
    assert body["visualization"]["plotly_figure"] is not None


def test_scenario_3_correlation_exact_math():
    df = data_manager.get_df("sample-retail")
    pair = df[["Discount", "Profit"]].dropna()
    exp_r, _ = stats.pearsonr(pair["Discount"], pair["Profit"])
    exp_rho, _ = stats.spearmanr(pair["Discount"], pair["Profit"])

    r = client.post(
        "/api/chat",
        json={
            "dataset_id": "sample-retail",
            "question": "Is there a relationship between discounts and profit?",
        },
    )
    assert r.status_code == 200
    body = r.json()
    _assert_seven_parts(body)
    raw = body["calculation"]["raw_metrics"]
    assert math.isclose(raw["pearson_r"], exp_r, abs_tol=1e-3)
    assert math.isclose(raw["spearman_rho"], exp_rho, abs_tol=1e-3)
    assert raw["n"] == len(pair)
    assert body["calculation"]["missing_excluded"] == len(df) - len(pair)
    assert body["visualization"]["chart_type"] == "scatter"
    assert any("causation" in w.lower() for w in body["result"]["warnings"])


def test_scenario_4_hypothesis_testing_exact_math():
    df = data_manager.get_df("sample-retail")
    disc_yes = df.loc[df["Discount_Applied"] == "Yes", "Sales"].dropna()
    disc_no = df.loc[df["Discount_Applied"] == "No", "Sales"].dropna()
    exp_t, exp_p = stats.ttest_ind(disc_yes, disc_no, equal_var=False, alternative="greater")

    r = client.post(
        "/api/chat",
        json={
            "dataset_id": "sample-retail",
            "question": "Does offering discounts significantly increase sales?",
            "alpha": 0.05,
        },
    )
    assert r.status_code == 200
    body = r.json()
    _assert_seven_parts(body)
    assert body["statistical_method"]["category"] == "statistical_inference"
    raw = body["calculation"]["raw_metrics"]
    assert math.isclose(raw["t_stat"], exp_t, abs_tol=1e-3)
    assert math.isclose(raw["p_value"], exp_p, abs_tol=1e-5)
    assert "H₀" in raw["h0"] and "H₁" in raw["h1"]


def test_scenario_5_churn_prediction_with_shap():
    r = client.post(
        "/api/chat",
        json={
            "dataset_id": "sample-retail",
            "question": "What is the probability that a customer will stop purchasing from our company?",
        },
    )
    assert r.status_code == 200
    body = r.json()
    _assert_seven_parts(body)
    assert body["statistical_method"]["category"] == "predictive_analytics"
    assert body["statistical_method"]["probability_kind"] == "ml_predicted"
    raw = body["calculation"]["raw_metrics"]
    assert 0.0 < raw["predicted_prob"] < 1.0
    assert raw["risk_category"] in ("Low Risk", "Medium Risk", "High Risk")
    assert len(raw["top_drivers"]) > 0
    assert body["visualization"]["plotly_figure"] is not None


@pytest.mark.parametrize(
    "question,expected_cat",
    [
        ("Calculate mean, median, mode, variance, std deviation, and quartiles for Sales.", "descriptive_statistics"),
        ("Show me the full correlation matrix heatmap.", "descriptive_statistics"),
        ("What is the expected value of Profit by Region?", "probability_analysis"),
        ("Using Bayes theorem, what is the posterior probability of Electronics given South?", "probability_analysis"),
        ("Check if Sales follows a normal probability distribution.", "probability_analysis"),
        ("Are Region and Product_Category independent using chi-square test?", "statistical_inference"),
        ("Is there a significant difference in Sales across Region using ANOVA?", "statistical_inference"),
        ("Run a Z-test comparing Sales across Discount_Applied.", "statistical_inference"),
        ("Calculate the 95% confidence interval for Profit.", "statistical_inference"),
        ("Run a linear regression predicting Profit from Discount and Sales.", "predictive_analytics"),
        ("Forecast Sales for the next 6 months.", "predictive_analytics"),
    ],
)
def test_additional_methods(question: str, expected_cat: str):
    r = client.post("/api/chat", json={"dataset_id": "sample-retail", "question": question})
    assert r.status_code == 200
    body = r.json()
    _assert_seven_parts(body)
    assert body["statistical_method"]["category"] == expected_cat


def test_upload_and_limitation_guardrail():
    csv_buf = io.StringIO()
    pd.DataFrame(
        {
            "City": ["A", "B", "A", "B", "A", "B"],
            "Spend": [100.0, 200.0, 110.0, 190.0, 120.0, np.nan],
        }
    ).to_csv(csv_buf, index=False)

    up = client.post(
        "/api/datasets/upload",
        files={"file": ("tiny_test.csv", csv_buf.getvalue().encode("utf-8"), "text/csv")},
    )
    assert up.status_code == 200
    ds_id = up.json()["dataset_id"]

    # Asking for churn on dataset without churn column MUST report limitation, never fabricate
    r = client.post(
        "/api/chat",
        json={"dataset_id": ds_id, "question": "What is the probability of customer churn?"},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["statistical_method"]["category"] == "data_limitation"
    assert body["result"]["headline_value"] == "Insufficient Data"

    # Descriptive stats on tiny dataset must exclude missing value honestly
    r2 = client.post(
        "/api/chat",
        json={"dataset_id": ds_id, "question": "Calculate the mean and median of Spend."},
    )
    assert r2.status_code == 200
    b2 = r2.json()
    assert b2["calculation"]["sample_size"] == 5
    assert b2["calculation"]["missing_excluded"] == 1
    assert math.isclose(b2["calculation"]["raw_metrics"]["mean"], 144.0, abs_tol=1e-5)


def test_messy_business_csv_currency_delimiter_and_dynamic_suggestions():
    """Simulate a real-world business export with semicolons, currency symbols, %, and custom categories."""
    raw_csv = (
        "Department;Branch;Revenue;Discount_Pct;Active\n"
        "Cardiology;EMEA;$1,200.50;10%;Yes\n"
        "Cardiology;APAC;$1,500.00;15%;Yes\n"
        "Pediatrics;EMEA;$850.25;5%;No\n"
        "Pediatrics;APAC;$920.75;0%;Yes\n"
        "Oncology;EMEA;$2,100.00;20%;No\n"
    )
    up = client.post(
        "/api/datasets/upload",
        files={"file": ("hospital_export.csv", raw_csv.encode("utf-8"), "text/csv")},
    )
    assert up.status_code == 200
    prof = up.json()
    ds_id = prof["dataset_id"]

    # Currency & percentage columns must be parsed cleanly as numeric
    assert "Revenue" in prof["numeric_columns"]
    assert "Discount_Pct" in prof["numeric_columns"]
    assert prof["row_count"] == 5

    # Suggestions MUST use actual uploaded values — never hardcoded Electronics/South!
    all_qs = " ".join(s["question"] for s in prof["scenario_suggestions"])
    assert "Electronics" not in all_qs
    assert "South" not in all_qs
    assert "Cardiology" in all_qs or "Revenue" in all_qs

    # Deleting user-uploaded dataset works cleanly
    del_r = client.delete(f"/api/datasets/{ds_id}")
    assert del_r.status_code == 200
    assert del_r.json()["deleted"] is True


def test_excel_multisheet_upload_and_switch():
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        pd.DataFrame({"Store": ["S1", "S2", "S1"], "Sales": [100, 200, 150]}).to_excel(
            writer, sheet_name="Q1_Sales", index=False
        )
        pd.DataFrame({"Channel": ["Web", "App", "Web"], "Orders": [40, 60, 50]}).to_excel(
            writer, sheet_name="Q2_Orders", index=False
        )
    buf.seek(0)

    up = client.post(
        "/api/datasets/upload",
        files={
            "file": (
                "business_report.xlsx",
                buf.getvalue(),
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )
        },
    )
    assert up.status_code == 200
    prof = up.json()
    assert prof["sheet_names"] == ["Q1_Sales", "Q2_Orders"]
    assert prof["active_sheet"] == "Q1_Sales"
    assert "Sales" in prof["numeric_columns"]

    sw = client.post(f"/api/datasets/{prof['dataset_id']}/sheet", json={"sheet_name": "Q2_Orders"})
    assert sw.status_code == 200
    prof2 = sw.json()
    assert prof2["active_sheet"] == "Q2_Orders"
    assert "Orders" in prof2["numeric_columns"]
    client.delete(f"/api/datasets/{prof['dataset_id']}")


def test_auth_and_per_user_chat_history_isolation(tmp_path, monkeypatch):
    from backend import main as main_mod
    from backend.auth_store import AuthHistoryStore

    temp_store = AuthHistoryStore(db_path=tmp_path / "test_auth.db")
    monkeypatch.setattr(main_mod, "auth_store", temp_store)

    # Signed-out user cannot read conversations
    anon = TestClient(app)
    assert anon.get("/api/auth/me").json()["user"] is None
    assert anon.get("/api/conversations").status_code == 401

    # Register Alice
    alice = TestClient(app)
    reg_a = alice.post(
        "/api/auth/register",
        json={"name": "Alice Analyst", "email": "alice@test.com", "password": "secret123"},
    )
    assert reg_a.status_code == 200
    assert reg_a.json()["user"]["email"] == "alice@test.com"
    assert alice.get("/api/auth/me").json()["user"]["name"] == "Alice Analyst"

    # Duplicate email rejected
    dup = anon.post(
        "/api/auth/register",
        json={"name": "Alice 2", "email": "alice@test.com", "password": "secret123"},
    )
    assert dup.status_code == 400

    # Alice asks two questions in one conversation
    c1 = alice.post(
        "/api/chat",
        json={
            "dataset_id": "sample-retail",
            "question": "What is the probability that a customer purchases an electronic product?",
        },
    )
    assert c1.status_code == 200
    conv_id = c1.json()["conversation_id"]
    assert conv_id is not None

    c2 = alice.post(
        "/api/chat",
        json={
            "dataset_id": "sample-retail",
            "question": "Is there a relationship between discounts and profit?",
            "conversation_id": conv_id,
        },
    )
    assert c2.status_code == 200
    assert c2.json()["conversation_id"] == conv_id

    # Alice sees 1 conversation with 4 messages (2 user + 2 assistant with saved reports)
    hist_a = alice.get("/api/conversations").json()
    assert len(hist_a) == 1
    assert hist_a[0]["message_count"] == 2
    detail_a = alice.get(f"/api/conversations/{conv_id}").json()
    assert len(detail_a["messages"]) == 4
    assert detail_a["messages"][1]["report"]["visualization"]["plotly_figure"] is not None

    # Register Bob — Bob MUST NOT see or delete Alice's conversation!
    bob = TestClient(app)
    bob.post(
        "/api/auth/register",
        json={"name": "Bob Manager", "email": "bob@test.com", "password": "password9"},
    )
    assert bob.get("/api/conversations").json() == []
    assert bob.get(f"/api/conversations/{conv_id}").status_code == 404
    assert bob.delete(f"/api/conversations/{conv_id}").status_code == 404

    # Alice logs out, logs back in with wrong/right password, then deletes chat
    alice.post("/api/auth/logout")
    assert alice.get("/api/auth/me").json()["user"] is None
    assert alice.post("/api/auth/login", json={"email": "alice@test.com", "password": "wrong"}).status_code == 401
    assert alice.post("/api/auth/login", json={"email": "alice@test.com", "password": "secret123"}).status_code == 200
    assert alice.delete(f"/api/conversations/{conv_id}").status_code == 200
    assert alice.get("/api/conversations").json() == []


def test_auto_generated_dashboard_endpoint():
    r = client.get("/api/datasets/sample-retail/dashboard")
    assert r.status_code == 200
    dash = r.json()
    assert dash["row_count"] == 1200
    assert len(dash["kpis"]) >= 4
    assert len(dash["charts"]) == 4
    for chart in dash["charts"]:
        assert chart["plotly_figure"] is not None
        assert "data" in chart["plotly_figure"]


def test_user_general_qa_time_ranking_group_ranking_and_offer_advisory():
    # 1. Exact screenshot question on sample dataset — must NEVER 500 and must give offer strategies
    r_offer = client.post(
        "/api/chat",
        json={
            "dataset_id": "sample-retail",
            "question": "what kind of offer can also be provided to increase sales with good profit ratre",
        },
    )
    assert r_offer.status_code == 200
    bo = r_offer.json()
    _assert_seven_parts(bo)
    assert bo["statistical_method"]["category"] == "business_advisory"
    assert "offer" in bo["direct_answer"].lower()

    # 2. "which month had highest sale" verified against direct pandas groupby
    df = data_manager.get_df("sample-retail").copy()
    df["_ym"] = pd.to_datetime(df["Order_Date"]).dt.strftime("%Y-%m")
    exp_sales_month = df.groupby("_ym")["Sales"].sum().idxmax()
    r_ms = client.post(
        "/api/chat",
        json={"dataset_id": "sample-retail", "question": "which month had highest sale"},
    )
    assert r_ms.status_code == 200
    bms = r_ms.json()
    _assert_seven_parts(bms)
    assert bms["calculation"]["raw_metrics"]["winner_period"] == exp_sales_month

    # 3. "which month has higher discount" verified against direct pandas mean groupby
    exp_disc_month = df.groupby("_ym")["Discount"].mean().idxmax()
    r_md = client.post(
        "/api/chat",
        json={"dataset_id": "sample-retail", "question": "which month has higher discount"},
    )
    assert r_md.status_code == 200
    bmd = r_md.json()
    _assert_seven_parts(bmd)
    assert bmd["calculation"]["raw_metrics"]["winner_period"] == exp_disc_month

    # 4. Group ranking: "which region has lowest profit"
    exp_low_reg = df.groupby("Region")["Profit"].sum().idxmin()
    r_gr = client.post(
        "/api/chat",
        json={"dataset_id": "sample-retail", "question": "which region has lowest profit"},
    )
    assert r_gr.status_code == 200
    assert r_gr.json()["calculation"]["raw_metrics"]["winner_group"] == exp_low_reg

    # 5. Simple aggregation: "total sales"
    r_tot = client.post(
        "/api/chat",
        json={"dataset_id": "sample-retail", "question": "total sales"},
    )
    assert r_tot.status_code == 200
    assert math.isclose(r_tot.json()["calculation"]["raw_metrics"]["sum"], float(df["Sales"].sum()), abs_tol=1e-1)

    # 6. Screenshot-like dataset (Customer_Purchase_Behaviour) without Sales/Profit/Date
    buf = io.StringIO()
    pd.DataFrame(
        {
            "Customer_ID": [f"C{i}" for i in range(40)],
            "Category": ["Electronics", "Clothing", "Home", "Beauty"] * 10,
            "Discount_Usage": [i % 5 for i in range(40)],
            "Annual_Income": [30000 + (i * 1500) % 50000 for i in range(40)],
        }
    ).to_csv(buf, index=False)
    up = client.post(
        "/api/datasets/upload",
        files={"file": ("Customer_Purchase_Behaviour.csv", buf.getvalue().encode("utf-8"), "text/csv")},
    )
    assert up.status_code == 200
    cust_id = up.json()["dataset_id"]

    # Must NEVER crash on offer question even when no Profit/Sales column exists!
    r_c = client.post(
        "/api/chat",
        json={
            "dataset_id": cust_id,
            "question": "what kind of offer can also be provided to increase sales with good profit ratre",
        },
    )
    assert r_c.status_code == 200
    _assert_seven_parts(r_c.json())

    # Honest limitation when asking "which month had highest sale" on a dataset with NO Date/Month column
    r_nomonth = client.post(
        "/api/chat",
        json={"dataset_id": cust_id, "question": "which month had highest sale"},
    )
    assert r_nomonth.status_code == 200
    assert r_nomonth.json()["statistical_method"]["category"] == "data_limitation"
    client.delete(f"/api/datasets/{cust_id}")


def test_ai_analyst_ast_safety_validator():
    from backend.ai_analyst import _validate_safe_python

    _validate_safe_python("result_summary = {'top': str(df['Sales'].max())}")
    for bad in ("import os", "open('x.csv')", "df.to_csv('a.csv')", "x = ().__class__.__base__"):
        with pytest.raises(ValueError):
            _validate_safe_python(bad)
