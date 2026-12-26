# VeriStat AI – AI-Powered Statistical Business Intelligence Assistant

<p align="center">
  <img src="https://img.shields.io/badge/AI-Powered-blue?style=for-the-badge" />
  <img src="https://img.shields.io/badge/Python-Statistical%20Engine-yellow?style=for-the-badge&logo=python" />
  <img src="https://img.shields.io/badge/Machine-Learning-purple?style=for-the-badge" />
  <img src="https://img.shields.io/badge/Business-Intelligence-teal?style=for-the-badge" />
</p>

## 🚀 Overview

**VeriStat AI** is an AI-powered Statistical Business Intelligence platform designed to transform raw business datasets into meaningful statistical insights, probability calculations, predictive analytics, and actionable business recommendations.

The platform enables users to upload business datasets and interact with their data using natural language.

Unlike traditional BI systems that primarily focus on dashboards and historical reporting, VeriStat AI combines statistical computing, probability analysis, machine learning, forecasting, and AI-powered conversational analytics in a single platform.

Its intelligent statistical engine identifies the appropriate analytical method, performs calculations using Python, validates results, and presents findings in an understandable format.

### 🎯 Vision

To simplify complex business analytics by making statistical intelligence accessible to everyone, including non-technical users.

---

## ❗ Problem Statement

Traditional Business Intelligence systems have several limitations:

- Manual data cleaning and preprocessing consume time.
- Different tools are required for analytics, visualization, and machine learning.
- Statistical analysis requires specialized knowledge.
- Traditional dashboards mainly present historical information.
- Probability calculations and hypothesis testing are not easily accessible to non-technical users.
- Business users struggle to convert analytical results into actionable decisions.
- Machine learning predictions often lack understandable explanations.

**VeriStat AI addresses these challenges through an integrated AI-powered statistical intelligence platform.**

---

## 💡 Proposed Solution

VeriStat AI provides an end-to-end analytical environment where users can:

1. Upload business datasets.
2. Automatically profile and preprocess data.
3. Perform exploratory data analysis.
4. Generate interactive business dashboards.
5. Ask statistical and probability-based questions.
6. Perform hypothesis testing and regression analysis.
7. Build machine learning models.
8. Predict future business outcomes.
9. Generate AI-powered explanations and recommendations.
10. Export analytical reports.

---

## ⭐ Key Features

### 1. Intelligent Dataset Upload
- Upload CSV, XLSX, XLS, TSV, JSON, and Parquet files.
- Multi-sheet Excel support.
- Automatic dataset profiling.
- Display total rows and columns.
- Detect missing values and duplicate records.
- Preview uploaded records.

### 2. Automated Data Preprocessing
- Missing value detection and handling.
- Duplicate record removal.
- Data type identification.
- Outlier detection.
- Data transformation.
- Feature encoding and scaling.

### 3. Descriptive Statistical Analysis

Automatically calculate:

- Mean
- Median
- Mode
- Variance
- Standard deviation
- Minimum and maximum
- Quartiles
- Percentiles
- Correlation
- Covariance

### 4. Probability and Bayesian Analysis

Perform probability calculations using uploaded datasets.

Supported techniques:

- Basic probability
- Conditional probability
- Joint probability
- Independent and dependent events
- Bayes' theorem
- Expected value
- Probability distributions

Example:

"What is the probability of a customer purchasing an electronic product given that they belong to the South region?"

The system identifies the relevant columns, calculates conditional probability, and explains the result.

### 5. Hypothesis Testing

Perform statistical significance testing using:

- Z-Test
- T-Test
- Chi-Square Test
- ANOVA

Display:
- Null hypothesis (H0)
- Alternative hypothesis (H1)
- Test statistic
- P-value
- Significance level
- Statistical conclusion

### 6. Regression Analysis

Support statistical modelling through:

- Simple Linear Regression
- Multiple Linear Regression
- Ordinary Least Squares (OLS)
- Regression diagnostics
- Model evaluation

### 7. Machine Learning Analytics

Support multiple machine learning approaches:

| Technique | Application |
|---|---|
| Classification | Customer churn and fraud detection |
| Regression | Sales and revenue prediction |
| Clustering | Customer segmentation |
| Anomaly Detection | Unusual transactions and expenses |
| Forecasting | Future sales and demand prediction |

Model evaluation includes:
- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- MAE
- RMSE
- R² Score

### 8. AI Statistical Chat Assistant

The core feature of VeriStat AI is its intelligent conversational analytics engine.

Users can ask questions in natural language without writing SQL queries or Python code.

**Example Questions:**

- Is there a relationship between discounts and profit?
- What is the probability of a customer purchasing a particular product?
- Does customer age influence purchasing behaviour?
- Is the difference in sales between two regions statistically significant?
- What is the average purchase amount?
- Which factors influence customer churn?
- Predict the next month's revenue.
- What is the probability of a customer belonging to a particular category?

### AI Response Structure

Every analytical response follows a structured seven-part format:

1. **Direct Answer** – A clear response to the user's question.
2. **Statistical Method** – The formula, test, or model selected.
3. **Calculation** – Actual calculations using Python.
4. **Result** – Numerical values, percentages, and statistical metrics.
5. **Visualization** – Relevant charts, graphs, or tables.
6. **Interpretation** – Explanation in simple language.
7. **Business Recommendation** – Actionable suggestions based on the findings.

### 9. Explainable AI (XAI)

Improve transparency and trust in machine learning predictions.

Features:
- Feature importance.
- SHAP explanations.
- Prediction interpretation.
- Influencing variables.
- Model performance evaluation.

### 10. Business Forecasting

Predict future business trends, including:

- Sales
- Revenue
- Demand
- Profit

Display forecasts with:
- Historical trends.
- Predicted values.
- Confidence intervals where supported.
- Forecast visualizations.

### 11. Interactive Visualization

Generate meaningful visual representations:

- Bar charts
- Line charts
- Pie charts
- Histograms
- Box plots
- Scatter plots
- Correlation heatmaps
- Forecasting graphs

### 12. Analytical Report Generation

Generate downloadable business intelligence reports containing:

- Dataset summary.
- Statistical findings.
- Probability analysis.
- Hypothesis testing results.
- Machine learning predictions.
- Visualizations.
- Business recommendations.

---

## 🛠️ Technology Stack

| Layer | Technologies |
|---|---|
| Frontend | React.js, Next.js, TypeScript |
| UI Styling | Tailwind CSS, Shadcn UI |
| Backend | Python, FastAPI |
| Data Processing | Pandas, NumPy |
| Statistical Computing | SciPy, Statsmodels |
| Machine Learning | Scikit-learn, XGBoost |
| Forecasting | Prophet |
| Explainable AI | SHAP |
| AI Integration | OpenAI API / LLM |
| Visualization | Plotly, Recharts |
| Database | PostgreSQL / SQLite |
| Authentication | JWT |
| Deployment | Docker, Cloud Hosting |
| Version Control | Git, GitHub |

---

## 🏗️ System Architecture

```text
             USER
               |
               v
       VERISTAT AI INTERFACE
          React / Next.js
               |
               v
        FASTAPI BACKEND
               |
       +-------+--------+
       |                |
       v                v
 DATA PROCESSING    AI QUESTION
     ENGINE         UNDERSTANDING
       |                |
       v                v
   PANDAS /         METHOD SELECTION
    NUMPY                |
       |                 v
       |          STATISTICAL ENGINE
       |                 |
       |          +------+------+
       |          |      |      |
       |          v      v      v
       |       SciPy  Statsmodels  ML
       |          |      |      |
       +----------+------+------+
                  |
                  v
           RESULT VALIDATION
                  |
                  v
          AI INTERPRETATION
                  |
                  v
         VISUALIZATION ENGINE
                  |
                  v
       STATISTICAL ANSWER REPORT
                  |
                  v
          BUSINESS DECISIONS
```

---

## 🔄 Application Workflow

```text
       User Authentication
                |
                v
         Upload Dataset
                |
                v
       Automatic Data Profiling
                |
                v
        Data Preprocessing
                |
                v
      Exploratory Data Analysis
                |
                v
       User Asks a Question
                |
                v
       AI Understands Intent
                |
                v
      Statistical Method Selection
                |
                v
       Python Statistical Engine
                |
                v
       Calculate and Validate
                |
                v
       Generate Visualizations
                |
                v
       AI Explains the Results
                |
                v
       Business Recommendations
```

---

## 📊 Example Use Case

**Dataset:** Customer Purchase Behaviour

**User Question:**

"Is there a relationship between customer age and purchase amount?"

The system automatically:

1. Identifies the customer age and purchase amount columns.
2. Checks the data types and missing values.
3. Selects an appropriate correlation method.
4. Calculates the correlation coefficient using Python.
5. Generates a scatter plot.
6. Interprets the statistical relationship.
7. Provides a business-level conclusion.

The numerical results are calculated from the uploaded dataset rather than generated by the language model.

---

## 🔐 Accuracy and Reliability

VeriStat AI follows a calculation-first approach.

- Statistical values must be computed using Python.
- Answers must be grounded in the uploaded dataset.
- Missing information must be clearly identified.
- Statistical assumptions must be checked where applicable.
- P-values and confidence intervals must be interpreted correctly.
- Correlation must not be presented as causation.
- Model predictions must be distinguished from observed data.
- The AI must not fabricate numerical results.

**Core principle: Every statistical answer should be supported by actual computation and verifiable evidence.**

---

## 🎨 User Interface

The VeriStat AI interface is designed as a professional statistical analytics workspace.

Main interface components:

- Dark-themed dashboard.
- Dataset workspace.
- File upload interface.
- Dataset profiling panel.
- Chat history.
- Dataset schema viewer.
- Statistical significance selector.
- AI assistant interface.
- Verified Python Statistical Engine indicator.
- Interactive analytical responses.

---

## 🚀 Future Enhancements

- Real-time database connections.
- Voice-based statistical queries.
- Automated executive report generation.
- Multi-dataset comparison.
- Advanced Bayesian modelling.
- Interactive statistical learning module.
- Automated business alerts.
- Collaborative analytics workspaces.
- Multilingual AI assistant.
- Advanced model monitoring.

---

## 🎓 Project Domain

- Artificial Intelligence
- Data Science
- Business Intelligence
- Statistical Computing
- Machine Learning
- Predictive Analytics
- Explainable AI
- Decision Support Systems

**Project Type:** Final-Year Academic Project / AI & Data Science Capstone

---

## 👩‍💻 Project Vision

VeriStat AI aims to bridge the gap between raw business data and intelligent decision-making.

By integrating statistical computing, probability analysis, machine learning, and conversational AI, the platform makes complex analytical techniques accessible through simple natural-language interactions.

**Upload Data. Ask Questions. Get Verified Statistical Answers. Make Smarter Decisions.**

---

## 📌 Disclaimer

Statistical outputs and predictions depend on the quality, completeness, and suitability of the uploaded dataset. Results should be interpreted in the context of the underlying statistical assumptions and business scenario.
