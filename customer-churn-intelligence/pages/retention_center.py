"""
Retention Center page for the Customer Churn Intelligence Platform.

Generates batch retention recommendations, allows filtering and export,
and tracks campaign effectiveness when follow-up data is available.
"""

import pandas as pd
import plotly.express as px
import streamlit as st

from utils.config import REPORTS_DIR
from utils.recommendations import get_batch_recommendations


def _format_recommendation_df(df: pd.DataFrame) -> pd.DataFrame:
    """
    Format the recommendations dataframe for display.

    Parameters
    ----------
    df : pd.DataFrame
        Raw recommendations dataframe.

    Returns
    -------
    pd.DataFrame
        Formatted dataframe.
    """
    display_df = df.copy()
    if "churn_probability" in display_df.columns:
        display_df["churn_probability"] = (display_df["churn_probability"] * 100).round(2).astype(str) + "%"
    if "estimated_revenue_impact" in display_df.columns:
        display_df["estimated_revenue_impact"] = display_df["estimated_revenue_impact"].apply(
            lambda v: f"${v:,.2f}" if pd.notna(v) else "$0.00"
        )
    if "expected_retention_uplift" in display_df.columns:
        display_df["expected_retention_uplift"] = (
            display_df["expected_retention_uplift"] * 100
        ).round(0).astype(int).astype(str) + "%"
    return display_df


def _effectiveness_tracker() -> None:
    """Render the campaign effectiveness tracking subsection."""
    st.subheader("📈 Campaign Effectiveness (Simulated)")
    st.markdown(
        "Track how retention campaigns influence churn rates over time. "
        "This dashboard provides a simulated view when historical follow-up "
        "data is not available."
    )
    simulated = pd.DataFrame(
        {
            "Month": ["Jan", "Feb", "Mar", "Apr", "May", "Jun"],
            "Predicted Churn %": [27.0, 25.5, 24.0, 22.5, 21.0, 19.5],
            "Actual Churn %": [26.5, 25.0, 23.0, 22.0, 20.5, 19.0],
            "Retention Actions": [120, 180, 240, 310, 380, 450],
        }
    )
    fig = px.line(
        simulated,
        x="Month",
        y=["Predicted Churn %", "Actual Churn %"],
        title="Churn Rate Trend (With Retention Programs)",
        markers=True,
    )
    fig.update_layout(plot_bgcolor="white")
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(simulated, use_container_width=True)


def render(predictions_df: pd.DataFrame) -> None:
    """
    Render the retention center page.

    Parameters
    ----------
    predictions_df : pd.DataFrame
        Dataframe with churn probabilities and risk levels.
    """
    st.title("🎯 Retention Center")
    st.markdown(
        "Prioritize customers, deploy targeted retention actions, and measure impact."
    )

    # Generate recommendations
    recs_df = get_batch_recommendations(predictions_df)

    # ------------------------------------------------------------------------
    # Filters
    # ------------------------------------------------------------------------
    st.sidebar.markdown("##### 🎯 Retention Filters")
    tier_options = ["All"] + sorted(recs_df["recommendation_tier"].dropna().unique().tolist())
    selected_tier = st.sidebar.selectbox("Recommendation Tier", tier_options)
    if selected_tier != "All":
        recs_df = recs_df[recs_df["recommendation_tier"] == selected_tier]

    min_prob = st.sidebar.slider(
        "Minimum Churn Probability",
        min_value=0.0,
        max_value=1.0,
        value=0.4,
        step=0.05,
    )
    recs_df = recs_df[recs_df["churn_probability"] >= min_prob]

    # ------------------------------------------------------------------------
    # KPI summary
    # ------------------------------------------------------------------------
    st.subheader("📊 Campaign Overview")
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Customers Targeted", f"{len(recs_df):,}")
    with col2:
        st.metric(
            "Estimated Revenue Impact",
            f"${recs_df['estimated_revenue_impact'].sum():,.0f}",
        )
    with col3:
        avg_prob = recs_df["churn_probability"].mean() * 100 if len(recs_df) else 0
        st.metric("Avg Churn Probability", f"{avg_prob:.1f}%")
    with col4:
        tier_counts = recs_df["recommendation_tier"].value_counts()
        top_tier = tier_counts.idxmax() if not tier_counts.empty else "N/A"
        st.metric("Top Tier", top_tier.title())

    st.markdown("---")

    # ------------------------------------------------------------------------
    # Distribution
    # ------------------------------------------------------------------------
    st.subheader("🥧 Tier Distribution")
    if not recs_df.empty:
        tier_dist = recs_df["recommendation_tier"].value_counts().reset_index()
        tier_dist.columns = ["Tier", "Count"]
        fig = px.pie(
            tier_dist,
            names="Tier",
            values="Count",
            color="Tier",
            color_discrete_sequence=px.colors.qualitative.Set2,
            hole=0.4,
            title="Customers by Retention Tier",
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No customers match the current filters.")

    st.markdown("---")

    # ------------------------------------------------------------------------
    # Top targets
    # ------------------------------------------------------------------------
    st.subheader("🚀 Top Customers for Retention Campaigns")
    if not recs_df.empty:
        top_targets = recs_df.sort_values("churn_probability", ascending=False).head(20)
        display_df = _format_recommendation_df(top_targets)
        st.dataframe(display_df, use_container_width=True)
    else:
        st.info("No targets available.")

    st.markdown("---")

    # ------------------------------------------------------------------------
    # Effectiveness tracking
    # ------------------------------------------------------------------------
    _effectiveness_tracker()

    st.markdown("---")

    # ------------------------------------------------------------------------
    # Export
    # ------------------------------------------------------------------------
    st.subheader("📥 Export Retention Recommendations")
    col_e1, col_e2 = st.columns(2)
    with col_e1:
        csv = recs_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "📄 Download Recommendations (CSV)",
            data=csv,
            file_name="retention_recommendations.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with col_e2:
        xlsx_path = REPORTS_DIR / "retention_recommendations.xlsx"
        try:
            recs_df.to_excel(xlsx_path, index=False)
            with open(xlsx_path, "rb") as f:
                st.download_button(
                    "📊 Download Recommendations (Excel)",
                    data=f.read(),
                    file_name="retention_recommendations.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    use_container_width=True,
                )
        except Exception:
            st.warning("Excel export unavailable; please use the CSV option.")
