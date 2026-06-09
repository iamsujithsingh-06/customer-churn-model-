"""
Explainability and EDA module for the Customer Churn Intelligence Platform.

This module provides:
- SHAP-based global and local explanations
- Plotly interactive EDA visualizations with business interpretations
- Helpers for downloading analytics figures
"""

from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import shap

from utils.config import PRIMARY_COLOR, SECONDARY_COLOR, setup_logger

logger = setup_logger(__name__)


# =============================================================================
# SHAP helpers
# =============================================================================
def compute_shap_values(model, X: np.ndarray, feature_names: List[str]) -> np.ndarray:
    """
    Compute SHAP values for the dataset using TreeExplainer when possible.

    Parameters
    ----------
    model : estimator
        Trained classifier.
    X : np.ndarray
        Feature matrix.
    feature_names : List[str]
        Feature names corresponding to X columns.

    Returns
    -------
    np.ndarray
        SHAP values (2D array).
    """
    try:
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X)
    except Exception:
        try:
            explainer = shap.Explainer(model, X, feature_names=feature_names)
            shap_values = explainer.shap_values(X)
        except Exception as exc:
            logger.warning(f"SHAP explainer failed: {exc}")
            raise

    # For tree models shap_values may be a list [neg, pos]
    if isinstance(shap_values, list):
        shap_values = shap_values[1] if len(shap_values) == 2 else shap_values[0]
    return np.array(shap_values)


def get_top_features(shap_values: np.ndarray, feature_names: List[str], top_n: int = 10) -> pd.DataFrame:
    """
    Aggregate mean absolute SHAP values into a ranked dataframe.

    Parameters
    ----------
    shap_values : np.ndarray
        SHAP value matrix.
    feature_names : List[str]
        Feature names.
    top_n : int, default=10
        Number of top features to return.

    Returns
    -------
    pd.DataFrame
        Ranked feature importance dataframe.
    """
    mean_abs = np.abs(shap_values).mean(axis=0)
    importance_df = pd.DataFrame(
        {"feature": feature_names, "mean_abs_shap": mean_abs}
    ).sort_values("mean_abs_shap", ascending=False).head(top_n).reset_index(drop=True)
    return importance_df


def explain_individual(shap_values_row: np.ndarray, feature_names: List[str], feature_values: np.ndarray, top_n: int = 5) -> Dict:
    """
    Build a structured explanation for a single customer.

    Parameters
    ----------
    shap_values_row : np.ndarray
        SHAP values for a single record.
    feature_names : List[str]
        Feature names.
    feature_values : np.ndarray
        Scaled feature values for the same record.
    top_n : int, default=5
        Number of top drivers and protective factors to include.

    Returns
    -------
    Dict
        Dictionary with churn drivers, protective factors, and the raw values.
    """
    contributions = list(zip(feature_names, shap_values_row, feature_values))
    sorted_contrib = sorted(contributions, key=lambda x: x[1], reverse=True)

    drivers = []
    protective = []
    for feature, shap_val, feat_val in sorted_contrib:
        impact = {
            "feature": feature,
            "shap_value": round(float(shap_val), 4),
            "feature_value": round(float(feat_val), 4),
        }
        if shap_val > 0:
            drivers.append(impact)
        else:
            protective.append(impact)

    return {
        "drivers": drivers[:top_n],
        "protective_factors": sorted(protective, key=lambda x: x["shap_value"])[:top_n],
    }


# =============================================================================
# EDA visualizations
# =============================================================================
def plot_churn_distribution(df: pd.DataFrame) -> go.Figure:
    """
    Bar chart of churn vs. non-churn counts.

    Parameters
    ----------
    df : pd.DataFrame
        Customer dataframe.

    Returns
    -------
    go.Figure
        Plotly bar chart.
    """
    counts = df["Churn"].value_counts().reset_index()
    counts.columns = ["Churn", "Count"]
    counts["Percentage"] = (counts["Count"] / counts["Count"].sum() * 100).round(2)
    fig = px.bar(
        counts,
        x="Churn",
        y="Count",
        color="Churn",
        text="Percentage",
        color_discrete_map={"Yes": "#DC3545", "No": "#28A745"},
        title="Customer Churn Distribution",
    )
    fig.update_traces(texttemplate="%{text}%", textposition="outside")
    fig.update_layout(showlegend=False, plot_bgcolor="white")
    return fig


def plot_contract_churn(df: pd.DataFrame) -> go.Figure:
    """
    Grouped bar chart of churn rate by contract type.

    Parameters
    ----------
    df : pd.DataFrame
        Customer dataframe.

    Returns
    -------
    go.Figure
        Plotly grouped bar chart.
    """
    grouped = (
        df.groupby(["Contract", "Churn"]).size().reset_index(name="Count")
    )
    fig = px.bar(
        grouped,
        x="Contract",
        y="Count",
        color="Churn",
        barmode="group",
        color_discrete_map={"Yes": "#DC3545", "No": "#28A745"},
        title="Churn by Contract Type",
    )
    fig.update_layout(plot_bgcolor="white")
    return fig


def plot_monthly_charges_box(df: pd.DataFrame) -> go.Figure:
    """
    Box plot of monthly charges by churn status.

    Parameters
    ----------
    df : pd.DataFrame
        Customer dataframe.

    Returns
    -------
    go.Figure
        Plotly box plot.
    """
    fig = px.box(
        df,
        x="Churn",
        y="MonthlyCharges",
        color="Churn",
        color_discrete_map={"Yes": "#DC3545", "No": "#28A745"},
        title="Monthly Charges Distribution by Churn Status",
    )
    fig.update_layout(plot_bgcolor="white", showlegend=False)
    return fig


def plot_tenure_distribution(df: pd.DataFrame) -> go.Figure:
    """
    Histogram showing tenure distribution split by churn.

    Parameters
    ----------
    df : pd.DataFrame
        Customer dataframe.

    Returns
    -------
    go.Figure
        Plotly histogram.
    """
    fig = px.histogram(
        df,
        x="tenure",
        color="Churn",
        nbins=30,
        barmode="overlay",
        opacity=0.7,
        color_discrete_map={"Yes": "#DC3545", "No": "#28A745"},
        title="Tenure Distribution by Churn Status",
    )
    fig.update_layout(plot_bgcolor="white")
    return fig


def plot_internet_service(df: pd.DataFrame) -> go.Figure:
    """
    Stacked bar chart of churn rate by InternetService type.

    Parameters
    ----------
    df : pd.DataFrame
        Customer dataframe.

    Returns
    -------
    go.Figure
        Plotly stacked bar chart.
    """
    grouped = (
        df.groupby(["InternetService", "Churn"]).size().reset_index(name="Count")
    )
    fig = px.bar(
        grouped,
        x="InternetService",
        y="Count",
        color="Churn",
        barmode="stack",
        color_discrete_map={"Yes": "#DC3545", "No": "#28A745"},
        title="Internet Service Analysis",
    )
    fig.update_layout(plot_bgcolor="white")
    return fig


def plot_payment_method(df: pd.DataFrame) -> go.Figure:
    """
    Stacked bar chart of churn by payment method.

    Parameters
    ----------
    df : pd.DataFrame
        Customer dataframe.

    Returns
    -------
    go.Figure
        Plotly stacked bar chart.
    """
    grouped = (
        df.groupby(["PaymentMethod", "Churn"]).size().reset_index(name="Count")
    )
    fig = px.bar(
        grouped,
        x="PaymentMethod",
        y="Count",
        color="Churn",
        barmode="stack",
        color_discrete_map={"Yes": "#DC3545", "No": "#28A745"},
        title="Churn by Payment Method",
    )
    fig.update_layout(plot_bgcolor="white", xaxis_tickangle=-30)
    return fig


def plot_correlation_heatmap(df: pd.DataFrame) -> go.Figure:
    """
    Correlation heatmap of numerical features with churn encoded as 0/1.

    Parameters
    ----------
    df : pd.DataFrame
        Customer dataframe.

    Returns
    -------
    go.Figure
        Plotly heatmap.
    """
    df_encoded = df.copy()
    df_encoded["Churn"] = df_encoded["Churn"].map({"Yes": 1, "No": 0})

    # Coerce known numeric columns that may still be object-typed (e.g. TotalCharges)
    for _col in ("tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen"):
        if _col in df_encoded.columns:
            df_encoded[_col] = pd.to_numeric(df_encoded[_col], errors="coerce")

    numerical = df_encoded.select_dtypes(include=[np.number])
    if numerical.empty:
        return go.Figure().update_layout(title="Correlation Heatmap (no numeric data)")
    corr = numerical.corr().round(2)
    fig = go.Figure(
        data=go.Heatmap(
            z=corr.values,
            x=corr.columns,
            y=corr.columns,
            colorscale="RdBu",
            zmin=-1,
            zmax=1,
            text=corr.values,
            texttemplate="%{text:.2f}",
            textfont={"size": 10},
        )
    )
    fig.update_layout(
        title="Correlation Heatmap (Numerical Features)",
        plot_bgcolor="white",
        xaxis_tickangle=-45,
    )
    return fig


def plot_demographics(df: pd.DataFrame) -> go.Figure:
    """
    Subplots of churn rate by demographic features.

    Parameters
    ----------
    df : pd.DataFrame
        Customer dataframe.

    Returns
    -------
    go.Figure
        Plotly figure with 2x2 subplots.
    """
    from plotly.subplots import make_subplots

    demographic_features = ["gender", "SeniorCitizen", "Partner", "Dependents"]
    fig = make_subplots(
        rows=2,
        cols=2,
        subplot_titles=demographic_features,
        vertical_spacing=0.12,
        horizontal_spacing=0.08,
    )

    positions = [(1, 1), (1, 2), (2, 1), (2, 2)]
    for feature, (row, col) in zip(demographic_features, positions):
        rates = (
            df.groupby(feature)["Churn"]
            .apply(lambda s: (s == "Yes").mean() * 100)
            .reset_index(name="Churn Rate (%)")
        )
        fig.add_trace(
            go.Bar(
                x=rates[feature].astype(str),
                y=rates["Churn Rate (%)"],
                marker_color=PRIMARY_COLOR,
                showlegend=False,
            ),
            row=row,
            col=col,
        )
    fig.update_layout(
        title="Churn Rate by Demographic Features",
        height=600,
        plot_bgcolor="white",
    )
    return fig


def get_business_insight(figure_name: str) -> str:
    """
    Return a business interpretation string for a given EDA chart.

    Parameters
    ----------
    figure_name : str
        Identifier of the figure (e.g., "churn_distribution").

    Returns
    -------
    str
        Business insight text.
    """
    insights = {
        "churn_distribution": (
            "Roughly 1 in 4 customers churn. A small reduction in this rate can "
            "translate into substantial retained revenue."
        ),
        "contract_churn": (
            "Month-to-month contracts churn at ~42% versus ~3% for two-year contracts. "
            "Contract length is one of the strongest churn levers."
        ),
        "monthly_charges": (
            "Customers who churn tend to have higher monthly charges, suggesting "
            "price sensitivity among at-risk segments."
        ),
        "tenure": (
            "New customers (0-12 months) churn at the highest rate. Onboarding and "
            "first-year loyalty programs are critical."
        ),
        "internet_service": (
            "Fiber optic customers churn more than DSL or non-internet customers, "
            "indicating potential service quality or pricing issues."
        ),
        "payment_method": (
            "Electronic check users churn at the highest rate, while automatic "
            "payments correlate with stronger retention."
        ),
        "correlation": (
            "Tenure and TotalCharges are negatively correlated with churn; monthly "
            "charges are positively correlated."
        ),
        "demographics": (
            "Senior citizens, customers without partners, and those without "
            "dependents churn at higher rates."
        ),
    }
    return insights.get(figure_name, "Insight not available.")


def fig_to_html(fig: go.Figure) -> str:
    """
    Convert a Plotly figure to an HTML string for download.

    Parameters
    ----------
    fig : go.Figure
        Plotly figure.

    Returns
    -------
    str
        HTML representation of the figure.
    """
    return fig.to_html(include_plotlyjs="cdn", full_html=True)
