"""
Analytics page for the Customer Churn Intelligence Platform.

Renders the full EDA suite, applies interactive filters, and provides
downloadable analytics reports.
"""

import pandas as pd
import streamlit as st

from utils.explainability import (
    fig_to_html,
    get_business_insight,
    plot_churn_distribution,
    plot_contract_churn,
    plot_correlation_heatmap,
    plot_demographics,
    plot_internet_service,
    plot_monthly_charges_box,
    plot_payment_method,
    plot_tenure_distribution,
)


def _apply_filters(df: pd.DataFrame) -> pd.DataFrame:
    st.sidebar.markdown("##### 🔍 Filters")
    filtered = df.copy()

    if "Contract" in df.columns:
        contract_options = ["All"] + sorted(df["Contract"].dropna().unique().tolist())
        selected_contract = st.sidebar.selectbox("Contract Type", contract_options)
        if selected_contract != "All":
            filtered = filtered[filtered["Contract"] == selected_contract]

    if "InternetService" in df.columns:
        internet_options = ["All"] + sorted(df["InternetService"].dropna().unique().tolist())
        selected_internet = st.sidebar.selectbox("Internet Service", internet_options)
        if selected_internet != "All":
            filtered = filtered[filtered["InternetService"] == selected_internet]

    if "segment" in df.columns:
        segment_options = ["All"] + sorted(df["segment"].dropna().unique().tolist())
        selected_segment = st.sidebar.selectbox("Customer Segment", segment_options)
        if selected_segment != "All":
            filtered = filtered[filtered["segment"] == selected_segment]

    return filtered


def _render_chart_section(
    title: str, plot_func, df: pd.DataFrame, insight_key: str, filename: str
) -> None:
    st.subheader(title)
    try:
        fig = plot_func(df)
        st.plotly_chart(fig, use_container_width=True)
        st.info(get_business_insight(insight_key))
        st.download_button(
            "📥 Download chart (HTML)",
            data=fig_to_html(fig),
            file_name=filename,
            mime="text/html",
        )
    except Exception as exc:
        st.warning(f"Could not render this chart: {exc}")
    st.markdown("---")


def render(df: pd.DataFrame, predictions_df: pd.DataFrame) -> None:
    st.title("📈 Analytics")
    st.markdown(
        "Interactive exploratory analysis of customer behavior and churn patterns."
    )

    if "segment" in predictions_df.columns and "segment" not in df.columns:
        merged = df.merge(
            predictions_df[["customerID", "segment", "churn_probability"]],
            on="customerID",
            how="left",
        )
    else:
        merged = df.copy()

    filtered = _apply_filters(merged)
    st.markdown(f"**{len(filtered):,}** customers match the active filters.")

    _render_chart_section(
        "1️⃣ Churn Distribution",
        plot_churn_distribution,
        filtered,
        "churn_distribution",
        "churn_distribution.html",
    )
    _render_chart_section(
        "2️⃣ Contract Type vs. Churn",
        plot_contract_churn,
        filtered,
        "contract_churn",
        "contract_churn.html",
    )
    _render_chart_section(
        "3️⃣ Monthly Charges vs. Churn",
        plot_monthly_charges_box,
        filtered,
        "monthly_charges",
        "monthly_charges.html",
    )
    _render_chart_section(
        "4️⃣ Tenure vs. Churn",
        plot_tenure_distribution,
        filtered,
        "tenure",
        "tenure_churn.html",
    )
    _render_chart_section(
        "5️⃣ Internet Service Analysis",
        plot_internet_service,
        filtered,
        "internet_service",
        "internet_service.html",
    )
    _render_chart_section(
        "6️⃣ Payment Method Analysis",
        plot_payment_method,
        filtered,
        "payment_method",
        "payment_method.html",
    )
    _render_chart_section(
        "7️⃣ Correlation Heatmap",
        plot_correlation_heatmap,
        filtered,
        "correlation",
        "correlation_heatmap.html",
    )
    _render_chart_section(
        "8️⃣ Demographic Analysis",
        plot_demographics,
        filtered,
        "demographics",
        "demographics.html",
    )

    st.subheader("📥 Export Full Analytics Report")
    try:
        csv = filtered.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download filtered dataset (CSV)",
            data=csv,
            file_name="filtered_churn_dataset.csv",
            mime="text/csv",
            use_container_width=True,
        )
    except Exception as exc:
        st.warning(f"Could not export dataset: {exc}")
