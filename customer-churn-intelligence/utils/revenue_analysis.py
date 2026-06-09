"""
Revenue impact analysis module for the Customer Churn Intelligence Platform.

This module computes total revenue, revenue at risk, potential loss, and
retention-driven savings, returning both numeric KPIs and a Plotly figure.
"""

from typing import Dict

import numpy as np
import pandas as pd
import plotly.express as px

from utils.config import (
    HIGH_RISK_THRESHOLD,
    LOW_RISK_THRESHOLD,
    MEDIUM_RISK_THRESHOLD,
    setup_logger,
)

logger = setup_logger(__name__)


def calculate_revenue_metrics(df: pd.DataFrame, probabilities: np.ndarray) -> Dict:
    """
    Compute the executive-level revenue KPIs.

    Parameters
    ----------
    df : pd.DataFrame
        Customer dataframe with at least 'MonthlyCharges' and 'Churn'.
    probabilities : np.ndarray
        Predicted churn probabilities aligned with df.

    Returns
    -------
    Dict
        Dictionary of revenue metrics.
    """
    work = df.copy().reset_index(drop=True)
    work["churn_probability"] = probabilities

    # Defensive: coerce charge columns to numeric (TotalCharges is read as
    # object/string in the real Telco CSV when tenure == 0).
    for _col in ("MonthlyCharges", "TotalCharges"):
        if _col in work.columns:
            work[_col] = pd.to_numeric(work[_col], errors="coerce").fillna(0.0)

    total_monthly_revenue = float(work["MonthlyCharges"].sum())
    total_annual_revenue = total_monthly_revenue * 12

    high_risk_mask = work["churn_probability"] >= HIGH_RISK_THRESHOLD
    medium_risk_mask = (work["churn_probability"] >= LOW_RISK_THRESHOLD) & (
        work["churn_probability"] < HIGH_RISK_THRESHOLD
    )
    low_risk_mask = work["churn_probability"] < LOW_RISK_THRESHOLD

    potential_monthly_loss = float(work.loc[high_risk_mask, "MonthlyCharges"].sum())
    potential_annual_loss = potential_monthly_loss * 12
    revenue_at_risk = float(work.loc[medium_risk_mask, "MonthlyCharges"].sum()) * 12

    # Revenue saved if we retain 50% of high-risk customers
    revenue_saved = potential_monthly_loss * 12 * 0.5

    churn_rate = (
        float((work["Churn"] == "Yes").mean() * 100) if "Churn" in work.columns else 0.0
    )
    customer_lifetime_value = float(work["TotalCharges"].mean()) if "TotalCharges" in work.columns else 0.0

    return {
        "total_monthly_revenue": round(total_monthly_revenue, 2),
        "total_annual_revenue": round(total_annual_revenue, 2),
        "potential_monthly_loss": round(potential_monthly_loss, 2),
        "potential_annual_loss": round(potential_annual_loss, 2),
        "revenue_at_risk": round(revenue_at_risk, 2),
        "revenue_saved": round(revenue_saved, 2),
        "churn_rate_pct": round(churn_rate, 2),
        "avg_customer_lifetime_value": round(customer_lifetime_value, 2),
        "high_risk_count": int(high_risk_mask.sum()),
        "medium_risk_count": int(medium_risk_mask.sum()),
        "low_risk_count": int(low_risk_mask.sum()),
    }


def plot_revenue_breakdown(metrics: Dict) -> "plotly.graph_objects.Figure":
    """
    Bar chart comparing total annual revenue, potential loss, and revenue saved.

    Parameters
    ----------
    metrics : Dict
        Output of :func:`calculate_revenue_metrics`.

    Returns
    -------
    plotly.graph_objects.Figure
        Plotly bar chart.
    """
    data = pd.DataFrame(
        {
            "Category": [
                "Total Annual Revenue",
                "Potential Annual Loss",
                "Revenue at Risk (Medium)",
                "Revenue Saved (Retention)",
            ],
            "Amount (USD)": [
                metrics["total_annual_revenue"],
                metrics["potential_annual_loss"],
                metrics["revenue_at_risk"],
                metrics["revenue_saved"],
            ],
        }
    )
    fig = px.bar(
        data,
        x="Category",
        y="Amount (USD)",
        color="Category",
        text="Amount (USD)",
        title="Revenue Impact Analysis",
        color_discrete_sequence=["#1E3A5F", "#DC3545", "#FFC107", "#28A745"],
    )
    fig.update_traces(texttemplate="$%{text:,.0f}", textposition="outside")
    fig.update_layout(showlegend=False, plot_bgcolor="white")
    return fig


def plot_risk_distribution(probabilities: np.ndarray) -> "plotly.graph_objects.Figure":
    """
    Stacked bar chart of customer count by risk tier.

    Parameters
    ----------
    probabilities : np.ndarray
        Predicted churn probabilities.

    Returns
    -------
    plotly.graph_objects.Figure
        Plotly figure.
    """
    high_count = int(np.sum(probabilities >= HIGH_RISK_THRESHOLD))
    medium_count = int(
        np.sum((probabilities >= LOW_RISK_THRESHOLD) & (probabilities < HIGH_RISK_THRESHOLD))
    )
    low_count = int(np.sum(probabilities < LOW_RISK_THRESHOLD))

    data = pd.DataFrame(
        {
            "Risk Level": ["High Risk", "Medium Risk", "Low Risk"],
            "Customers": [high_count, medium_count, low_count],
            "Color": ["#DC3545", "#FFC107", "#28A745"],
        }
    )
    fig = px.bar(
        data,
        x="Risk Level",
        y="Customers",
        color="Risk Level",
        text="Customers",
        color_discrete_map={
            "High Risk": "#DC3545",
            "Medium Risk": "#FFC107",
            "Low Risk": "#28A745",
        },
        title="Customer Risk Stratification",
    )
    fig.update_traces(texttemplate="%{text:,}", textposition="outside")
    fig.update_layout(showlegend=False, plot_bgcolor="white")
    return fig


def plot_monthly_revenue_trend(df: pd.DataFrame) -> "plotly.graph_objects.Figure":
    """
    Plot average monthly revenue per tenure month, useful as a proxy trend.

    Parameters
    ----------
    df : pd.DataFrame
        Customer dataframe containing tenure and MonthlyCharges.

    Returns
    -------
    plotly.graph_objects.Figure
        Plotly line chart.
    """
    if "tenure" not in df.columns or "MonthlyCharges" not in df.columns:
        return px.line(title="Monthly Revenue Trend (insufficient data)")

    trend = (
        df.groupby("tenure")
        .agg(avg_revenue=("MonthlyCharges", "mean"), customers=("MonthlyCharges", "size"))
        .reset_index()
    )
    trend["total_revenue"] = trend["avg_revenue"] * trend["customers"]
    fig = px.line(
        trend,
        x="tenure",
        y="total_revenue",
        title="Total Monthly Revenue by Tenure (Customer Lifecycle)",
        labels={"tenure": "Tenure (months)", "total_revenue": "Total Monthly Revenue ($)"},
    )
    fig.update_traces(line_color="#1E3A5F", line_width=3)
    fig.update_layout(plot_bgcolor="white")
    return fig
