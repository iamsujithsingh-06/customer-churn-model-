"""
Executive Dashboard page for the Customer Churn Intelligence Platform.

Renders KPI cards, segment distribution, risk stratification, revenue trend,
and the top at-risk customers.
"""

import pandas as pd
import plotly.express as px
import streamlit as st

from utils.config import PRIMARY_COLOR, REPORTS_DIR, setup_logger
from utils.recommendations import get_batch_recommendations
from utils.revenue_analysis import (
    calculate_revenue_metrics,
    plot_monthly_revenue_trend,
    plot_revenue_breakdown,
    plot_risk_distribution,
)
from utils.segmentation import (
    get_segment_kpis,
    plot_segments,
)

logger = setup_logger(__name__)


@st.cache_data(show_spinner="Computing revenue metrics...")
def _compute_revenue_metrics(probabilities_tuple: tuple, monthly_charges_tuple: tuple, churn_tuple: tuple) -> dict:
    """Compute revenue metrics from cached tuple-serialized data."""
    df = pd.DataFrame({
        "churn_probability": list(probabilities_tuple),
        "MonthlyCharges": list(monthly_charges_tuple),
        "Churn": list(churn_tuple),
        "TotalCharges": [0.0] * len(probabilities_tuple),
    })
    return calculate_revenue_metrics(df, df["churn_probability"].values)


@st.cache_data(show_spinner="Running customer segmentation...")
def _cached_segmentation(_df_hash: str, df: pd.DataFrame, prob_tuple: tuple, n_clusters: int = 4) -> tuple:
    """Cache segmentation results so KMeans does not re-run on every render."""
    from utils.segmentation import perform_segmentation
    probs = pd.Series(prob_tuple).values if isinstance(prob_tuple, tuple) else prob_tuple
    return perform_segmentation(df, probs, n_clusters=n_clusters)


def _kpi_card(label: str, value: str, delta: str = "") -> str:
    """Return the HTML for a styled KPI card."""
    delta_html = f'<div style="font-size: 0.85rem; opacity: 0.9; margin-top: 0.3rem;">{delta}</div>' if delta else ""
    return f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            {delta_html}
        </div>
    """


def render(predictions_df: pd.DataFrame, dataset_info: dict) -> None:
    """
    Render the executive dashboard.

    Parameters
    ----------
    predictions_df : pd.DataFrame
        Dataframe augmented with churn probabilities and risk levels.
    dataset_info : dict
        Summary statistics for the dataset.
    """
    st.title("🎯 Executive Dashboard")
    st.markdown("Real-time view of customer churn risk, revenue impact, and segment performance.")

    # ------------------------------------------------------------------------
    # Compute derived data with caching
    # ------------------------------------------------------------------------
    try:
        revenue_metrics = _compute_revenue_metrics(
            tuple(predictions_df["churn_probability"].values),
            tuple(predictions_df["MonthlyCharges"].values),
            tuple(predictions_df["Churn"].values),
        )
    except Exception as exc:
        logger.warning(f"Revenue metrics computation failed: {exc}")
        revenue_metrics = {
            "churn_rate_pct": 0.0, "potential_annual_loss": 0.0,
            "high_risk_count": 0, "avg_customer_lifetime_value": 0.0,
            "total_monthly_revenue": 0.0, "total_annual_revenue": 0.0,
            "potential_monthly_loss": 0.0, "revenue_at_risk": 0.0,
            "revenue_saved": 0.0, "medium_risk_count": 0, "low_risk_count": 0,
        }

    # ------------------------------------------------------------------------
    # KPI cards (each wrapped individually so one failure doesn't affect others)
    # ------------------------------------------------------------------------
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        try:
            st.markdown(
                _kpi_card(
                    "Total Customers",
                    f"{dataset_info['rows']:,}",
                    f"Churned: {dataset_info['churn_count']:,}",
                ),
                unsafe_allow_html=True,
            )
        except Exception as exc:
            st.metric("Total Customers", "N/A")
            logger.warning(f"Total Customers KPI failed: {exc}")
    with col2:
        try:
            st.markdown(
                _kpi_card(
                    "Churn Rate",
                    f"{revenue_metrics['churn_rate_pct']:.1f}%",
                    f"Retained: {100 - revenue_metrics['churn_rate_pct']:.1f}%",
                ),
                unsafe_allow_html=True,
            )
        except Exception as exc:
            st.metric("Churn Rate", "N/A")
            logger.warning(f"Churn Rate KPI failed: {exc}")
    with col3:
        try:
            st.markdown(
                _kpi_card(
                    "Revenue at Risk",
                    f"${revenue_metrics['potential_annual_loss']:,.0f}",
                    f"High risk: {revenue_metrics['high_risk_count']:,} customers",
                ),
                unsafe_allow_html=True,
            )
        except Exception as exc:
            st.metric("Revenue at Risk", "N/A")
            logger.warning(f"Revenue at Risk KPI failed: {exc}")
    with col4:
        try:
            st.markdown(
                _kpi_card(
                    "Avg Lifetime Value",
                    f"${revenue_metrics['avg_customer_lifetime_value']:,.0f}",
                    f"CLV-based prioritization",
                ),
                unsafe_allow_html=True,
            )
        except Exception as exc:
            st.metric("Avg Lifetime Value", "N/A")
            logger.warning(f"Avg Lifetime Value KPI failed: {exc}")

    st.markdown("---")

    # ------------------------------------------------------------------------
    # Model performance metrics (defensive: any missing metric => 0.0)
    # ------------------------------------------------------------------------
    try:
        st.subheader("🎯 Model Performance")
        metadata = st.session_state.get("artifacts", {}).get("metadata", {}) or {}
        model_metrics = metadata.get("metrics", {}) or {}
        model_name = metadata.get("model_name", "Unknown")
        accuracy = float(model_metrics.get("accuracy", 0.0))
        precision = float(model_metrics.get("precision", 0.0))
        recall = float(model_metrics.get("recall", 0.0))
        f1 = float(model_metrics.get("f1", 0.0))
        roc_auc = float(model_metrics.get("roc_auc", 0.0))
        cv_roc_auc = float(model_metrics.get("cv_roc_auc", 0.0))
        m1, m2, m3, m4, m5 = st.columns(5)
        with m1:
            st.metric("Accuracy", f"{accuracy:.4f}")
        with m2:
            st.metric("Precision", f"{precision:.4f}")
        with m3:
            st.metric("Recall", f"{recall:.4f}")
        with m4:
            st.metric("F1 Score", f"{f1:.4f}")
        with m5:
            st.metric("ROC-AUC", f"{roc_auc:.4f}")
        st.caption(
            f"Best model: **{model_name}** · CV ROC-AUC: {cv_roc_auc:.4f}"
        )
    except Exception as exc:
        st.warning(f"Model performance section unavailable: {exc}")

    st.markdown("---")

    # ------------------------------------------------------------------------
    # Segment distribution and risk stratification
    # ------------------------------------------------------------------------
    try:
        st.subheader("📊 Customer Segments & Risk Distribution")
        col_left, col_right = st.columns(2)

        with col_left:
            df_hash = str(hash(tuple(predictions_df["customerID"].astype(str).head(500))))
            prob_tuple = tuple(predictions_df["churn_probability"].values)
            df_with_segments, segment_stats, coords_df = _cached_segmentation(
                df_hash, predictions_df, prob_tuple
            )
            st.session_state["segmented_df"] = df_with_segments
            st.session_state["segment_stats"] = segment_stats
            st.session_state["segment_coords"] = coords_df

            seg_counts = (
                df_with_segments.groupby("segment").size().reset_index(name="count")
            )
            fig_pie = px.pie(
                seg_counts,
                names="segment",
                values="count",
                title="Customer Segment Distribution",
                color="segment",
                color_discrete_sequence=px.colors.qualitative.Set2,
                hole=0.4,
            )
            fig_pie.update_layout(plot_bgcolor="white")
            st.plotly_chart(fig_pie, use_container_width=True)

            with st.expander("View segment statistics"):
                st.dataframe(segment_stats, use_container_width=True)

        with col_right:
            fig_risk = plot_risk_distribution(predictions_df["churn_probability"].values)
            st.plotly_chart(fig_risk, use_container_width=True)

            seg_kpis = get_segment_kpis(segment_stats)
            st.markdown("##### Segment KPIs")
            for kpi in seg_kpis:
                st.markdown(
                    f"- **{kpi['segment']}** — {kpi['size']:,} customers · "
                    f"Churn rate: {kpi['churn_rate']:.1f}% · "
                    f"Avg churn prob: {kpi['avg_churn_probability']*100:.1f}%"
                )
    except Exception as exc:
        st.warning(f"Segmentation section unavailable: {exc}")

    st.markdown("---")

    # ------------------------------------------------------------------------
    # Revenue trend and PCA scatter
    # ------------------------------------------------------------------------
    st.subheader("💰 Revenue Impact & Segment Visualization")
    col_a, col_b = st.columns(2)
    with col_a:
        try:
            fig_rev = plot_revenue_breakdown(revenue_metrics)
            st.plotly_chart(fig_rev, use_container_width=True)
        except Exception as exc:
            st.warning(f"Revenue breakdown chart unavailable: {exc}")
    with col_b:
        try:
            fig_trend = plot_monthly_revenue_trend(predictions_df)
            st.plotly_chart(fig_trend, use_container_width=True)
        except Exception as exc:
            st.warning(f"Revenue trend chart unavailable: {exc}")

    try:
        fig_pca = plot_segments(coords_df)
        st.plotly_chart(fig_pca, use_container_width=True)
    except Exception as exc:
        st.warning(f"Segment visualization unavailable: {exc}")

    st.markdown("---")

    # ------------------------------------------------------------------------
    # Top at-risk customers
    # ------------------------------------------------------------------------
    try:
        st.subheader("🚨 Top 5 At-Risk Customers")
        top_risky = (
            predictions_df.sort_values("churn_probability", ascending=False)
            .head(5)[
                [
                    "customerID",
                    "Contract",
                    "tenure",
                    "MonthlyCharges",
                    "churn_probability",
                    "risk_level",
                ]
            ]
            .reset_index(drop=True)
        )
        top_risky["churn_probability"] = (top_risky["churn_probability"] * 100).round(2).astype(str) + "%"
        st.dataframe(top_risky, use_container_width=True)
    except Exception as exc:
        st.warning(f"Top at-risk customers unavailable: {exc}")

    # ------------------------------------------------------------------------
    # Export
    # ------------------------------------------------------------------------
    st.markdown("### 📥 Export Reports")
    col_e1, col_e2 = st.columns(2)
    with col_e1:
        try:
            full_export = predictions_df.copy()
            csv = full_export.to_csv(index=False).encode("utf-8")
            st.download_button(
                "📄 Download Full Predictions (CSV)",
                data=csv,
                file_name="churn_predictions.csv",
                mime="text/csv",
                use_container_width=True,
            )
        except Exception as exc:
            st.warning(f"CSV export unavailable: {exc}")
    with col_e2:
        try:
            recs_df = get_batch_recommendations(predictions_df)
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
            except Exception as exc:
                logger.warning(f"Excel export failed: {exc}")
                csv2 = recs_df.to_csv(index=False).encode("utf-8")
                st.download_button(
                    "📊 Download Recommendations (CSV)",
                    data=csv2,
                    file_name="retention_recommendations.csv",
                    mime="text/csv",
                    use_container_width=True,
                )
        except Exception as exc:
            st.warning(f"Recommendation export unavailable: {exc}")
