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
    """
    Apply sidebar-style filters to the dataframe.

    Parameters
    ----------
    df : pd.DataFrame
        Input dataframe.

    Returns
    -------
    pd.DataFrame
        Filtered dataframe.
    """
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


def render(df: pd.DataFrame, predictions_df: pd.DataFrame) -> None:
    """
    Render the analytics page.

    Parameters
    ----------
    df : pd.DataFrame
        Raw dataframe.
    predictions_df : pd.DataFrame
        Predictions dataframe.
    """
    st.title("📈 Analytics")
    st.markdown(
        "Interactive exploratory analysis of customer behavior and churn patterns."
    )

    # Use the predictions dataframe to ensure segment is available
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

    # ------------------------------------------------------------------------
    # Section 1: Churn Distribution
    # ------------------------------------------------------------------------
    st.subheader("1️⃣ Churn Distribution")
    fig1 = plot_churn_distribution(filtered)
    st.plotly_chart(fig1, use_container_width=True)
    st.info(get_business_insight("churn_distribution"))
    st.download_button(
        "📥 Download chart (HTML)",
        data=fig_to_html(fig1),
        file_name="churn_distribution.html",
        mime="text/html",
    )

    st.markdown("---")

    # ------------------------------------------------------------------------
    # Section 2: Contract Type vs. Churn
    # ------------------------------------------------------------------------
    st.subheader("2️⃣ Contract Type vs. Churn")
    fig2 = plot_contract_churn(filtered)
    st.plotly_chart(fig2, use_container_width=True)
    st.info(get_business_insight("contract_churn"))
    st.download_button(
        "📥 Download chart (HTML)",
        data=fig_to_html(fig2),
        file_name="contract_churn.html",
        mime="text/html",
    )

    st.markdown("---")

    # ------------------------------------------------------------------------
    # Section 3: Monthly Charges vs. Churn
    # ------------------------------------------------------------------------
    st.subheader("3️⃣ Monthly Charges vs. Churn")
    fig3 = plot_monthly_charges_box(filtered)
    st.plotly_chart(fig3, use_container_width=True)
    st.info(get_business_insight("monthly_charges"))
    st.download_button(
        "📥 Download chart (HTML)",
        data=fig_to_html(fig3),
        file_name="monthly_charges.html",
        mime="text/html",
    )

    st.markdown("---")

    # ------------------------------------------------------------------------
    # Section 4: Tenure vs. Churn
    # ------------------------------------------------------------------------
    st.subheader("4️⃣ Tenure vs. Churn")
    fig4 = plot_tenure_distribution(filtered)
    st.plotly_chart(fig4, use_container_width=True)
    st.info(get_business_insight("tenure"))
    st.download_button(
        "📥 Download chart (HTML)",
        data=fig_to_html(fig4),
        file_name="tenure_churn.html",
        mime="text/html",
    )

    st.markdown("---")

    # ------------------------------------------------------------------------
    # Section 5: Internet Service Analysis
    # ------------------------------------------------------------------------
    st.subheader("5️⃣ Internet Service Analysis")
    fig5 = plot_internet_service(filtered)
    st.plotly_chart(fig5, use_container_width=True)
    st.info(get_business_insight("internet_service"))
    st.download_button(
        "📥 Download chart (HTML)",
        data=fig_to_html(fig5),
        file_name="internet_service.html",
        mime="text/html",
    )

    st.markdown("---")

    # ------------------------------------------------------------------------
    # Section 6: Payment Method
    # ------------------------------------------------------------------------
    st.subheader("6️⃣ Payment Method Analysis")
    fig6 = plot_payment_method(filtered)
    st.plotly_chart(fig6, use_container_width=True)
    st.info(get_business_insight("payment_method"))
    st.download_button(
        "📥 Download chart (HTML)",
        data=fig_to_html(fig6),
        file_name="payment_method.html",
        mime="text/html",
    )

    st.markdown("---")

    # ------------------------------------------------------------------------
    # Section 7: Correlation Heatmap
    # ------------------------------------------------------------------------
    st.subheader("7️⃣ Correlation Heatmap")
    fig7 = plot_correlation_heatmap(filtered)
    st.plotly_chart(fig7, use_container_width=True)
    st.info(get_business_insight("correlation"))
    st.download_button(
        "📥 Download chart (HTML)",
        data=fig_to_html(fig7),
        file_name="correlation_heatmap.html",
        mime="text/html",
    )

    st.markdown("---")

    # ------------------------------------------------------------------------
    # Section 8: Demographics
    # ------------------------------------------------------------------------
    st.subheader("8️⃣ Demographic Analysis")
    fig8 = plot_demographics(filtered)
    st.plotly_chart(fig8, use_container_width=True)
    st.info(get_business_insight("demographics"))
    st.download_button(
        "📥 Download chart (HTML)",
        data=fig_to_html(fig8),
        file_name="demographics.html",
        mime="text/html",
    )

    st.markdown("---")

    # ------------------------------------------------------------------------
    # Batch export
    # ------------------------------------------------------------------------
    st.subheader("📥 Export Full Analytics Report")
    csv = filtered.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download filtered dataset (CSV)",
        data=csv,
        file_name="filtered_churn_dataset.csv",
        mime="text/csv",
        use_container_width=True,
    )
