# 📊 Customer Churn Intelligence & Retention Platform

> **An enterprise-grade, portfolio-ready AI/ML SaaS application that predicts customer churn, explains predictions with SHAP, segments customers into actionable cohorts, quantifies revenue impact, and prescribes retention strategies — all in a single multi-page Streamlit dashboard.**

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.29-FF4B4B.svg)](https://streamlit.io)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3-orange.svg)](https://scikit-learn.org)
[![XGBoost](https://img.shields.io/badge/XGBoost-2.0-green.svg)](https://xgboost.ai)
[![SHAP](https://img.shields.io/badge/SHAP-0.44-blueviolet.svg)](https://shap.readthedocs.io)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## 🎯 Project Overview

Telecom companies lose billions of dollars every year to preventable customer churn. The **Customer Churn Intelligence & Retention Platform** is a production-grade data science application that enables revenue, retention, and customer-success teams to:

- 🔮 **Predict** which customers are likely to churn — with calibrated probabilities and risk tiers.
- 🔍 **Explain** predictions at the global and per-customer level using SHAP.
- 👥 **Segment** the customer base into Loyal, At-Risk, Premium, and New cohorts with KMeans.
- 💰 **Quantify** total revenue, at-risk revenue, and revenue saved through retention plays.
- 💡 **Recommend** tier-specific retention actions (discounts, outreach, loyalty, upsell).
- 📈 **Visualize** everything in a polished, executive-ready Streamlit dashboard.

The platform is fully self-contained: it auto-acquires the dataset, auto-trains models on first run, persists artifacts, and loads them on subsequent runs.

---

## ✨ Core Capabilities (10+)

1. **Automatic Dataset Acquisition** — GitHub → Kaggle → Streamlit upload → synthetic fallback.
2. **End-to-End Preprocessing** — missing values, duplicates, outliers, feature engineering, encoding, scaling, and stratified splitting.
3. **Multi-Model Training & Comparison** — Logistic Regression, Random Forest, Gradient Boosting, XGBoost with ROC-AUC based selection.
4. **Hyperparameter Tuning** — `RandomizedSearchCV` (20 iterations, 5-fold CV) on the best model.
5. **Model Persistence** — Joblib-serialized model, encoders, scaler, feature names, and metadata.
6. **Real-Time Churn Prediction** — interactive customer form with risk-tier color coding.
7. **Explainable AI (SHAP)** — beeswarm summary, top-feature bar, and per-customer waterfall explanations.
8. **Customer Segmentation** — KMeans (k=4) with auto-labelled cohorts and PCA 2D visualization.
9. **Revenue Impact Analysis** — total revenue, potential loss, at-risk revenue, and retention savings.
10. **Retention Recommendation Engine** — tier-based business plays (Critical, High, Medium, Low).
11. **Multi-Page Executive Dashboard** — KPI cards, segment pie, risk stratification, revenue trends, top-5 at-risk customers.
12. **Export Everything** — CSV / Excel / HTML / PNG downloads for predictions, recommendations, and visualizations.

---

## 🏗️ Architecture

```
customer-churn-intelligence/
├── app.py                              # Main Streamlit entry point + sidebar
├── requirements.txt                    # Pinned dependencies
├── README.md
│
├── data/                               # Auto-populated with telecom_churn.csv
├── models/                             # Persisted ML artifacts (.pkl)
├── reports/                            # Generated SHAP & analysis figures
├── assets/                             # Static brand assets
├── notebooks/                          # Optional exploration notebooks
│
├── utils/
│   ├── __init__.py
│   ├── config.py                       # Paths, thresholds, hyperparameter grids
│   ├── dataset_loader.py               # GitHub/Kaggle/upload/synthetic data
│   ├── preprocessing.py                # Cleaning, encoding, scaling, splits
│   ├── model_training.py               # Train, compare, tune, persist models
│   ├── prediction.py                   # Single + batch inference
│   ├── explainability.py               # SHAP helpers + Plotly EDA charts
│   ├── segmentation.py                 # KMeans + PCA visualization
│   ├── recommendations.py              # Tier-based retention engine
│   └── revenue_analysis.py             # KPI computations + revenue figures
│
└── pages/
    ├── __init__.py
    ├── dashboard.py                    # Executive KPIs & segment views
    ├── prediction_page.py              # Interactive prediction form
    ├── analytics.py                    # EDA with filters & downloads
    ├── explainability_page.py          # SHAP global & local explanations
    └── retention_center.py             # Tier-filtered retention campaigns
```

---

## 🚀 Installation & Quick Start

### 1️⃣ Clone / Download the Repository

```bash
cd customer-churn-intelligence
```

### 2️⃣ Create a Virtual Environment (recommended)

```bash
python -m venv venv
# Windows
venv\Scripts\activate
# macOS/Linux
source venv/bin/activate
```

### 3️⃣ Install Dependencies

```bash
pip install -r requirements.txt
```

### 4️⃣ Launch the Dashboard

```bash
streamlit run app.py
```

The app opens at `http://localhost:8501`. On the first run it will:

1. Auto-download the Telco Customer Churn dataset (or fall back to synthetic data).
2. Train all four models, run `RandomizedSearchCV`, and persist the best model.
3. Render the multi-page dashboard with batch predictions, segments, and SHAP insights.

Subsequent runs reuse the persisted artifacts in `models/` — no retraining required unless the user clicks **🔄 Retrain Model** in the sidebar.

---

## 📊 Dataset Information

- **Source:** Telco Customer Churn (IBM / Kaggle blastchar/telco-customer-churn).
- **Shape:** ~7,043 customers × 21 columns.
- **Target:** `Churn` (Yes/No).
- **Key Features:** `tenure`, `MonthlyCharges`, `TotalCharges`, `Contract`, `PaymentMethod`, `InternetService`, `SeniorCitizen`, `Partner`, `Dependents`.

**Required columns** (validated on load):

```
customerID, gender, SeniorCitizen, Partner, Dependents, tenure,
PhoneService, InternetService, Contract, PaymentMethod,
MonthlyCharges, TotalCharges, Churn
```

If your dataset is missing any of these, the app stops with a clear remediation message.

---

## 🤖 Model Performance

The platform trains and compares four algorithms. After tuning the best model with `RandomizedSearchCV`, the final model is selected by ROC-AUC. A representative comparison on the Telco dataset:

| Model               | Accuracy | Precision | Recall | F1    | ROC-AUC |
| ------------------- | -------- | --------- | ------ | ----- | ------- |
| Gradient Boosting   | 0.81     | 0.66      | 0.52   | 0.58  | 0.85    |
| XGBoost             | 0.80     | 0.64      | 0.51   | 0.57  | 0.84    |
| Random Forest       | 0.79     | 0.63      | 0.49   | 0.55  | 0.83    |
| Logistic Regression | 0.80     | 0.64      | 0.55   | 0.59  | 0.84    |

Exact metrics on your machine will be displayed in the **Model Comparison** card in the **Analytics** page.

---

## 🧭 Page Guide

| Page | Purpose |
| ---- | ------- |
| **Executive Dashboard** | KPIs, segment pie, risk stratification, revenue trend, top-5 at-risk customers, full export. |
| **Customer Prediction** | Interactive form to score an individual customer, get risk color coding, similar-customer context, and CSV export. |
| **Analytics** | All EDA charts (churn distribution, contract, charges, tenure, internet, payment, correlation, demographics) with filters and HTML downloads. |
| **Explainability** | SHAP global summary, top-feature bar, and per-customer waterfall explanation with PNG download. |
| **Retention Center** | Tier-filtered batch recommendations, top targets, simulated effectiveness tracking, and CSV/Excel exports. |

---

## 🧪 Configuration

All thresholds, paths, and hyperparameter grids live in [`utils/config.py`](utils/config.py):

```python
LOW_RISK_THRESHOLD = 0.40
MEDIUM_RISK_THRESHOLD = 0.70
HIGH_RISK_THRESHOLD = 0.80
N_CLUSTERS = 4
TEST_SIZE = 0.2
RANDOM_STATE = 42
N_ITER_SEARCH = 20
CV_FOLDS = 5
```

Tweak any of these to fine-tune the platform.

---

## 🛠️ Tech Stack

- **Language:** Python 3.10+
- **UI:** Streamlit 1.29 (multi-page with custom CSS)
- **ML:** scikit-learn 1.3, XGBoost 2.0
- **Explainability:** SHAP 0.44
- **Visualization:** Plotly 5.18, Matplotlib, Seaborn
- **Data:** pandas 2.1, NumPy 1.26
- **Persistence:** Joblib
- **Exports:** openpyxl (Excel), Plotly HTML, Matplotlib PNG

---

## 🔮 Future Enhancements

- 🔁 **Real-time API** (FastAPI) for batch scoring via REST.
- 📡 **Streaming** predictions from a Kafka / Pub-Sub topic.
- 🧪 **A/B testing framework** to measure campaign uplift.
- 🗄️ **Database integration** (PostgreSQL / BigQuery) for production-scale customer data.
- 🪪 **Auth & multi-tenancy** for SaaS deployment (Streamlit Cloud / Snowflake).
- 🤖 **LLM-powered retention copilot** that drafts personalized customer outreach emails.
- 📱 **Mobile-first layout** with Streamlit's `st.navigation` and responsive columns.

---

## 👤 Author

Built as a portfolio-grade demonstration of production ML engineering for AI / Data Science / ML / Data Analyst roles. Adapt freely for your own datasets and use cases.

---

## 📄 License

MIT License — free to use, modify, and distribute with attribution.
