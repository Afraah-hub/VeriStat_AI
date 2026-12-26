"""Evidence-grounded 7-part statistical response builder (OpenAI + template engine)."""

from __future__ import annotations

import json
from typing import Any

from .config import config
from .models import AnalysisPlan, ChatResponse


def _template_narrative(facts: dict[str, Any], plan: AnalysisPlan) -> tuple[str, str, str, list[str]]:
    """Return (direct_answer, interpretation, business_recommendation, follow_ups) strictly from computed facts."""
    kind = facts.get("kind", "")
    follow_ups: list[str] = []

    if kind == "basic_probability":
        ev, col = facts["event_val"], facts["event_col"]
        pct = facts["percentage"]
        n_ev, n_tot = facts["event_count"], facts["total_count"]
        unit = facts["unit"]
        direct = f"Based on the uploaded dataset, the actual empirical probability that a {unit} matches **{col} = '{ev}'** is **{pct}** ({n_ev:,} out of {n_tot:,})."
        interp = (
            f"Roughly **{pct}** of observed {unit}s ({n_ev:,} of {n_tot:,}) fall into '{ev}', "
            f"with a 95% Wilson confidence interval of **{facts['ci_low']} to {facts['ci_high']}**. "
            "Because this is an empirical probability calculated directly from historical records (not an ML prediction), "
            "it reflects actual past behavior in your dataset."
        )
        rec = (
            f"Use **{pct}** as your baseline demand share for '{ev}' when planning inventory, promotions, and budgeting. "
            f"Compare this rate conditionally across regions or segments to uncover high-propensity customer pockets."
        )
        follow_ups = [
            f"Show descriptive statistics for the main numeric column in this dataset.",
            f"Show me the full correlation matrix heatmap.",
        ]
        return direct, interp, rec, follow_ups

    if kind == "conditional_probability":
        ev, cd = facts["event_val"], facts["cond_val"]
        p_cond = facts["p_a_given_b"]
        p_all = facts["p_a"]
        lift = facts.get("lift")
        dep_word = "NOT independent (statistically dependent)" if not facts["independent"] else "consistent with independence"
        direct = f"The conditional probability **P({ev} | {cd}) = {p_cond}** ({facts['n_ab']:,} of {facts['n_b']:,} in '{cd}')."
        interp = (
            f"Among records belonging to **{facts['cond_col']} = '{cd}'**, **{p_cond}** include '{ev}', "
            f"compared to **{p_all}** overall and **{facts['p_a_given_not_b']}** outside '{cd}'. "
            f"That represents a **{lift}× lift** over the baseline. "
            f"The Chi-square independence test (p = {facts['p_independence']}) indicates these events are **{dep_word}**."
        )
        rec = (
            f"Target **{ev}** campaigns, stock allocation, and cross-sell bundles specifically toward **'{cd}'** if lift > 1× "
            "to maximize conversion efficiency. Conversely, investigate why non-target segments convert at a lower rate."
        )
        follow_ups = [
            f"Run a Chi-square test of independence between {facts['event_col']} and {facts['cond_col']}.",
            f"What is the overall probability of {ev}?",
        ]
        return direct, interp, rec, follow_ups

    if kind == "correlation":
        cx, cy = facts["col_x"], facts["col_y"]
        r, rho = facts["pearson_r"], facts["spearman_rho"]
        strength, direction = facts["strength"], facts["direction"]
        sig_text = "statistically significant" if facts["significant"] else "not statistically significant"
        direct = f"There is a **{strength} {direction}** relationship between **{cx}** and **{cy}** (Pearson r = **{r}**, Spearman ρ = **{rho}**, {sig_text} at α = {facts['alpha']})."
        interp = (
            f"A Pearson correlation of **{r}** (R² = {facts['r_squared']:.3f}) means **{cx}** linearly accounts for "
            f"**{facts['r_squared']*100:.1f}%** of the variance in **{cy}**. "
            f"The non-parametric Spearman rank correlation (ρ = **{rho}**) confirms the monotonic direction. "
            "**Important:** Correlation measures co-movement, NOT causation — confounding factors may influence both metrics."
        )
        if not facts["significant"]:
            rec = (
                f"Because no statistically significant linear relationship was detected between **{cx}** and **{cy}** (p ≥ {facts['alpha']}), "
                f"avoid changing your **{cx}** policy based solely on **{cy}**. Instead, explore segment-level differences or other stronger drivers."
            )
        elif direction == "negative":
            rec = (
                f"Because higher **{cx}** is significantly associated with lower **{cy}**, audit your current {cx} policy carefully. "
                "Test capped tiers or targeted rules via a controlled A/B experiment to protect profitability before scaling."
            )
        elif direction == "positive":
            rec = (
                f"Because **{cx}** and **{cy}** move together positively, evaluate whether driving **{cx}** causally lifts **{cy}** "
                "with a controlled experiment, and monitor segments where the relationship breaks down."
            )
        else:
            rec = f"Since linear association between **{cx}** and **{cy}** is negligible, avoid relying on {cx} alone to predict or steer {cy}."
        follow_ups = [
            f"Run a linear regression predicting {cy} from {cx}.",
            "Show me the full correlation matrix heatmap.",
        ]
        return direct, interp, rec, follow_ups

    if kind == "t_test_2samp":
        m, la, lb = facts["metric_col"], facts["label_a"], facts["label_b"]
        rej = facts["reject_h0"]
        p_str = "< 0.0001" if (facts["p_value"] is not None and facts["p_value"] < 0.0001) else f"{facts['p_value']:.4f}"
        direct = (
            f"**Yes — reject H₀.** There is statistically significant evidence that **{m}** differs between **{la}** "
            f"(mean = {facts['mean_a']:,.2f}) and **{lb}** (mean = {facts['mean_b']:,.2f}), t = **{facts['t_stat']}**, p = **{p_str}**."
            if rej
            else f"**No — fail to reject H₀.** There is insufficient statistical evidence at α = {facts['alpha']} that **{m}** differs between **{la}** and **{lb}** (p = **{p_str}**)."
        )
        pct_str = f"{facts['pct_diff']:+.2f}%" if facts.get("pct_diff") is not None else "N/A"
        mw_str = f"{facts['mann_whitney_p']:.4e}" if facts.get("mann_whitney_p") is not None else "N/A"
        diff_val = facts.get("diff") or 0.0
        interp = (
            f"The observed difference in average **{m}** is **{diff_val:+,.2f}** ({pct_str}) "
            f"with an effect size of Cohen's d = **{facts.get('cohens_d', 'N/A')}** "
            f"(n₁ = {facts['n_a']:,}, n₂ = {facts['n_b']:,}). "
            f"The non-parametric Mann-Whitney U check (p = {mw_str}) provides robustness against skewed distributions. "
            "Remember: statistical significance measures evidence against chance, while Cohen's d indicates practical business magnitude."
        )
        rec = (
            f"Because **{la}** shows a statistically significant difference in **{m}**, pair this finding with margin/profit impact "
            "and confirm causation with a randomized A/B test before rolling out policy changes company-wide."
            if rej
            else f"Avoid expanding **{la}** solely on the expectation of lifting **{m}**; focus on segment-specific testing or alternative growth levers."
        )
        follow_ups = [
            "Show me the full correlation matrix heatmap.",
            f"Calculate the 95% confidence interval for {m}.",
        ]
        return direct, interp, rec, follow_ups

    if kind == "churn_prediction":
        prob = facts["predicted_prob"]
        actual = facts["actual_rate"]
        risk = facts["risk_category"]
        drivers = ", ".join([d[0] for d in facts["top_drivers"][:3]])
        direct = (
            f"The trained **{facts['best_model']}** classifier estimates an average **predicted churn probability of {prob}** "
            f"(**{risk}**), compared to the historical actual churn rate of **{actual}**."
        )
        interp = (
            f"Evaluated with 5-fold stratified cross-validation, **{facts['best_model']}** achieved a ROC-AUC of **{facts['cv_auc']}** "
            f"(held-out Test AUC = **{facts['test_auc']}**). "
            f"Out of **{facts['n']:,}** customers, **{facts['high_risk_count']:,} ({facts['high_risk_pct']})** are flagged as **High Risk (≥65%)**. "
            f"According to **{facts['explain_method']}**, the top features driving churn risk are **{drivers}**. "
            "Note that this is an ML-estimated probability, distinct from the observed historical churn rate."
        )
        rec = (
            f"Prioritize proactive retention outreach for the **{facts['high_risk_count']:,} High-Risk customers**, "
            f"targeting the root drivers (**{drivers}**) with service recovery, loyalty incentives, or proactive check-ins."
        )
        top_driver_col = facts["top_drivers"][0][0] if facts.get("top_drivers") else ""
        follow_ups = [
            "Show me the full correlation matrix heatmap.",
            f"Calculate descriptive statistics for {top_driver_col}." if top_driver_col else "Describe the key numeric column.",
        ]
        return direct, interp, rec, follow_ups

    if kind == "descriptive_summary":
        col = facts["column"]
        direct = (
            f"For **{col}** (n = {facts['n']:,}), the **mean is {facts['mean']:,.2f}**, **median is {facts['median']:,.2f}**, "
            f"**std dev is {facts['std']:,.2f}**, spanning from **{facts['min']:,.2f}** to **{facts['max']:,.2f}**."
        )
        interp = (
            f"The middle 50% of observations lie within an IQR of **{facts['iqr']:,.2f}**, with skewness = **{facts['skewness']}**. "
            f"We detected **{facts['outliers']:,}** potential IQR outliers. "
            + (
                "The distribution appears reasonably consistent with normality."
                if facts.get("normality_passed")
                else "The distribution deviates from normality, so the median and IQR are safer summary benchmarks than mean and SD."
            )
        )
        rec = (
            f"Inspect the **{facts['outliers']:,} outlier records** in **{col}** to determine whether they represent data errors, "
            "bulk enterprise orders, or high-value VIP customers deserving tailored strategy."
        )
        follow_ups = [
            f"Check the 95% confidence interval for the mean of {col}.",
            f"Fit a normal probability distribution to {col}.",
        ]
        return direct, interp, rec, follow_ups

    if kind == "anova":
        direct = (
            f"One-Way ANOVA {'**rejects H₀**' if facts['reject_h0'] else '**fails to reject H₀**'}: "
            f"F = **{facts['f_stat']}**, p = **{facts['p_value']:.4e}**, η² = **{facts['eta_squared']}** across {facts['k']} groups of **{facts['group_col']}**."
        )
        interp = (
            f"Roughly **{facts['eta_squared']*100:.2f}%** of variance in **{facts['metric_col']}** is explained by **{facts['group_col']}**. "
            + (
                f"Tukey HSD post-hoc comparisons identified significant pairs: {'; '.join(facts['posthoc_pairs'][:3])}."
                if facts.get("posthoc_pairs")
                else "No single group pair separated strongly enough in post-hoc checks."
            )
        )
        rec = (
            f"Reallocate budget and sales enablement toward top-performing **{facts['group_col']}** segments while diagnosing operational gaps in lower-mean groups."
            if facts["reject_h0"]
            else f"Performance is statistically uniform across **{facts['group_col']}**; explore other segmentation dimensions (e.g., Customer Segment or Channel)."
        )
        return direct, interp, rec, [f"Calculate the 95% confidence interval for {facts['metric_col']}."]

    if kind == "chi_square":
        direct = (
            f"Chi-square test of independence {'**rejects H₀**' if facts['reject_h0'] else '**fails to reject H₀**'}: "
            f"χ² = **{facts['chi2']}**, df = **{facts['dof']}**, p = **{facts['p_value']:.4e}** (Cramér's V = **{facts['cramers_v']}**)."
        )
        interp = (
            f"There is {'statistically significant evidence of association' if facts['reject_h0'] else 'no sufficient evidence of association'} "
            f"between **{facts['col_1']}** and **{facts['col_2']}** across n = {facts['n']:,} observations. "
            f"Cramér's V = **{facts['cramers_v']}** measures the practical strength of this association (0 = none, 1 = perfect)."
        )
        rec = (
            f"Tailor category assortment, staffing, and marketing messaging by **{facts['col_1']}** × **{facts['col_2']}** combinations rather than treating them uniformly."
            if facts["reject_h0"]
            else f"Treat **{facts['col_1']}** and **{facts['col_2']}** as statistically independent for planning purposes."
        )
        return direct, interp, rec, []

    if kind == "sales_forecasting":
        direct = (
            f"Projected **{facts['metric_col']}** over the next **{facts['horizon']} months** totals **{facts['forecast_total']:,.2f}** "
            f"using **{facts['model']}** (trend: **{facts['trend_dir']}**, {facts['slope']:+,.2f}/month)."
        )
        interp = (
            f"Across **{facts['periods']} historical monthly periods**, the linear trend slope is **{facts['slope']:+,.2f}/month** "
            f"(p = **{facts['trend_p']:.4e}**). Forecast uncertainty widens across future horizons, captured by the 95% prediction interval ribbon."
        )
        rec = (
            f"Plan inventory, hiring, and working capital around the forecasted **{facts['forecast_total']:,.2f}** baseline while stress-testing budgets against the 95% lower and upper bounds."
        )
        return direct, interp, rec, []

    if kind == "regression":
        direct = f"OLS regression explains **{facts['r2']*100:.1f}%** of variance in **{facts['target']}** (R² = **{facts['r2']}**, Adj. R² = **{facts['adj_r2']}**, RMSE = **{facts['rmse']:,.2f}**)."
        interp = f"The joint F-test (p = {facts['f_pvalue']:.4e}) assesses whether predictors collectively explain **{facts['target']}** better than a constant mean. Review individual p-values in the table to separate significant predictors from noise."
        rec = f"Focus operational levers on statistically significant predictors with meaningful effect magnitudes, and verify assumptions (residual normality & multicollinearity) before deployment."
        return direct, interp, rec, []

    if kind == "bayes_theorem":
        direct = f"By Bayes' Theorem, updating prior **{facts['prior']}** with evidence **{facts['ev']}** yields posterior probability **{facts['posterior']}** for **{facts['hyp']}**."
        interp = f"Observing **{facts['ev']}** shifts the probability of **{facts['hyp']}** from its unconditional baseline of **{facts['prior']}** to **{facts['posterior']}** across n = {facts['n']:,} observations."
        rec = f"Use Bayesian updating to refine risk scores and trigger alerts dynamically whenever new customer evidence arrives."
        return direct, interp, rec, []

    if kind == "expected_value":
        direct = f"The empirical expected value is **E[{facts['value_col']}] = {facts['expected_value']:,.2f}** (n = {facts['n']:,})."
        interp = f"Expected value weights every observed outcome by its empirical probability. It represents the long-run average outcome per transaction or unit."
        rec = f"Compare expected value against customer acquisition and fulfillment costs to ensure positive unit economics."
        return direct, interp, rec, []

    if kind == "probability_distribution":
        direct = f"Fitted Normal distribution for **{facts['column']}**: **N(μ = {facts['mu']:,.2f}, σ = {facts['sigma']:,.2f})** (KS test p = {facts['ks_p']:.4f})."
        interp = f"A Kolmogorov-Smirnov test checks whether the observed values follow a theoretical bell curve. Deviations suggest skewness, multi-modality, or heavy tails."
        rec = f"If p < 0.05, use empirical percentiles or non-parametric methods instead of assuming Normal z-score thresholds."
        return direct, interp, rec, []

    if kind == "confidence_interval":
        direct = f"The **{facts['conf_pct']}% confidence interval** for the mean of **{facts['column']}** is **[{facts['ci_low']:,.2f}, {facts['ci_high']:,.2f}]** (mean = {facts['mean']:,.2f})."
        interp = f"Based on n = {facts['n']:,} observations, we can be {facts['conf_pct']}% confident the estimation procedure captures the true population mean within this interval."
        rec = "Use the lower bound for conservative revenue/budget planning and the upper bound for capacity stress-testing."
        return direct, interp, rec, []

    if kind == "z_test" or kind == "z_test_prop":
        direct = f"Z-test result: z = **{facts['z_stat']}**, p = **{facts['p_value']:.4e}** → **{'Reject H₀' if facts['reject_h0'] else 'Fail to reject H₀'}** at α = {facts['alpha']}."
        interp = f"Using the large-sample normal approximation across n = {facts['n']:,}, the test evaluates whether observed differences exceed random sampling variability."
        rec = "Combine statistical significance with practical effect size before taking business action."
        return direct, interp, rec, []

    if kind == "time_ranking":
        wp = facts["winner_period"]
        wv = facts["winner_value"]
        agg = facts["agg_label"]
        met = facts["metric_col"]
        d = facts["direction"]
        pl = facts["period_label"]
        extra = f" {facts['cal_month_note']}" if facts.get("cal_month_note") else ""
        direct = (
            f"**{wp}** had the **{d} {agg.lower()} {met}** at **{wv:,.2f}** "
            f"({facts['diff_vs_avg_pct']:+.1f}% vs. period average of {facts['overall_period_avg']:,.2f}, n = {facts['winner_count']:,} records).{extra}"
        )
        ru = (
            f" The runner-up period was **{facts['runner_up']}** ({facts['runner_up_value']:,.2f})."
            if facts.get("runner_up")
            else ""
        )
        interp = (
            f"Across **{facts['n_periods']} {pl.lower()} periods** ({facts['n']:,} valid observations), "
            f"**{wp}** stood out with {agg.lower()} **{met}** of **{wv:,.2f}**.{ru}"
        )
        rec = (
            f"Replicate the pricing, campaign, and inventory playbook used in **{wp}** if you want to lift **{met}**, "
            "or investigate why lower periods lagged and run targeted seasonal offers there."
            if d == "highest"
            else f"Diagnose what drove the dip during **{wp}** (seasonality, stockouts, or promo fatigue) and schedule targeted promotions to lift performance."
        )
        return direct, interp, rec, [f"Forecast {met} for the next 6 months.", f"Show descriptive statistics for {met}."]

    if kind == "group_ranking":
        wg = facts["winner_group"]
        wv = facts["winner_value"]
        agg = facts["agg_label"]
        met = facts["metric_col"]
        gc = facts["group_col"]
        d = facts["direction"]
        direct = (
            f"**{wg}** has the **{d} {agg.lower()} {met}** across **{gc}**, with **{wv:,.2f}** "
            f"(n = {facts['winner_count']:,} records)."
        )
        interp = f"Ranked across all groups in **{gc}** using {facts['n']:,} valid records, **{wg}** leads at **{wv:,.2f}**."
        rec = f"Focus retention and expansion investments on top **{gc}** performers like **{wg}**, and evaluate whether lagging groups need tailored pricing or bundles."
        return direct, interp, rec, [f"Is there a statistically significant difference in {met} across {gc}?" if met != "Records" else f"Show the full correlation matrix heatmap."]

    if kind == "aggregation":
        val = facts["value"]
        met = facts["metric_col"]
        if facts.get("agg") == "count":
            direct = f"There are **{val:,}** matching records for **{facts['filter_desc']}** (**{facts['pct']}%** of the {facts['n']:,}-row dataset)."
            interp = f"Exact filtered count computed directly over all {facts['n']:,} rows."
            rec = "Compare this segment count against revenue/profit share to check whether volume matches business value."
        else:
            direct = f"The **{facts['agg'].lower()} {met}** ({facts['filter_desc']}) is **{val:,.2f}** across **{facts['n']:,}** valid records."
            interp = f"Computed directly across n = {facts['n']:,} non-missing records with zero imputation."
            rec = f"Track **{met}** across time or segments to spot outliers driving the {facts['agg'].lower()}."
        return direct, interp, rec, [f"Calculate mean, median, mode, variance, std deviation, and quartiles for {met}." if met != "records" else "Give me key insights from this dataset."]

    if kind == "business_advisory":
        return (
            facts["direct_answer"],
            facts["interpretation"],
            facts["business_recommendation"],
            [
                "Show me the full correlation matrix heatmap.",
                "Give me key insights and top segments from this dataset.",
            ],
        )

    # Limitation / fallback
    msg = facts.get("limitation_message", "Insufficient data to compute an accurate statistical result.")
    return (
        f"**Unable to calculate accurately:** {msg}",
        "To protect analytical integrity, I never invent missing observations or fabricate statistical values when required columns or sample counts are missing.",
        "Upload a dataset containing the required columns/outcome labels, or ask a question mapped to the columns currently loaded.",
        [],
    )


def _explain_with_openai(
    question: str,
    plan: AnalysisPlan,
    facts: dict[str, Any],
    bundle: dict[str, Any],
) -> tuple[str, str, str, list[str]] | None:
    client = config.get_openai_client()
    if client is None:
        return None
    system_prompt = """You are a senior Data Analyst & Statistician writing an executive-ready, evidence-based explanation.
STRICT ACCURACY RULES:
- Use ONLY numbers present in the provided computed `facts` JSON. NEVER invent, alter, round inconsistently, or hallucinate any metric.
- Clearly distinguish empirical actual probability from ML-predicted probability when applicable.
- Never claim causation from correlation or observational tests.
- Mention sample size and key assumptions briefly.

Return ONLY valid JSON:
{
  "direct_answer": "1-2 crisp sentences directly answering the question with exact computed numbers.",
  "interpretation": "Clear plain-English statistical interpretation (3-4 sentences).",
  "business_recommendation": "Concrete, actionable business recommendation grounded in the findings (2-3 sentences).",
  "follow_up_questions": ["short relevant follow-up 1", "short relevant follow-up 2"]
}"""
    try:
        resp = client.chat.completions.create(
            model=config.active_model,
            temperature=0.2,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": json.dumps(
                        {
                            "question": question,
                            "method": bundle["method_info"].method_name,
                            "probability_kind": bundle["method_info"].probability_kind,
                            "facts": facts,
                            "warnings": bundle["result"].warnings,
                        }
                    ),
                },
            ],
            timeout=15.0,
        )
        data = json.loads(resp.choices[0].message.content or "{}")
        if not data.get("direct_answer"):
            return None
        return (
            str(data["direct_answer"]),
            str(data.get("interpretation", "")),
            str(data.get("business_recommendation", "")),
            [str(x) for x in data.get("follow_up_questions", [])][:3],
        )
    except Exception:
        return None


def build_chat_response(
    question: str,
    dataset_id: str,
    plan: AnalysisPlan,
    bundle: dict[str, Any],
) -> ChatResponse:
    """Assemble the complete mandatory 7-part statistical ChatResponse."""
    facts = bundle.get("facts", {})
    explainer_source = "template_engine"

    explained = None
    if config.has_openai() and plan.category != "data_limitation":
        explained = _explain_with_openai(question, plan, facts, bundle)
        if explained is not None:
            explainer_source = "openai"

    if explained is None:
        explained = _template_narrative(facts, plan)

    direct_answer, interpretation, business_rec, follow_ups = explained

    return ChatResponse(
        query=question,
        dataset_id=dataset_id,
        planner_source=plan.planner_source,
        explainer_source=explainer_source,  # type: ignore[arg-type]
        direct_answer=direct_answer,
        statistical_method=bundle["method_info"],
        calculation=bundle["calculation"],
        result=bundle["result"],
        visualization=bundle["visualization"],
        interpretation=interpretation,
        business_recommendation=business_rec,
        limitations=bundle.get("limitations", []),
        follow_up_questions=follow_ups,
    )
