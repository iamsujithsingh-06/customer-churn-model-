"""
Explainability page for the Customer Churn Intelligence Platform.

Renders SHAP-based global and local explanations and lets users inspect
individual customer predictions.
"""

from io import StringIO

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from utils.config import REPORTS_DIR
from utils.explainability import (
    compute_shap_values,
    explain_individual,
    get_top_features,
)
from utils.preprocessing import preprocess_data


@st.cache_data(show_spinner="Computing SHAP values...")
def cached_shap(_model_id: int, _model, X: np.ndarray, feature_names: list) -> np.ndarray:
    """
    Cache SHAP value computation.

    Parameters
    ----------
    _model_id : int
        Unique identifier (e.g., id(model)) to invalidate the cache.
    _model : estimator
        Trained model.
    X : np.ndarray
        Feature matrix.
    feature_names : list
        Feature names.

    Returns
    -------
    np.ndarray
        SHAP value matrix.
    """
    return compute_shap_values(_model, X, feature_names)


def _shap_summary_plot(shap_values: np.ndarray, X: np.ndarray, feature_names: list) -> plt.Figure:
    """
    Create a SHAP beeswarm summary plot.

    Parameters
    ----------
    shap_values : np.ndarray
        SHAP value matrix.
    X : np.ndarray
        Feature matrix.
    feature_names : list
        Feature names.

    Returns
    -------
    plt.Figure
        Matplotlib figure.
    """
    import shap

    plt.figure(figsize=(10, 7))
    shap.summary_plot(shap_values, X, feature_names=feature_names, show=False, plot_size=None)
    fig = plt.gcf()
    plt.tight_layout()
    return fig


def _shap_bar_plot(importance_df: pd.DataFrame) -> plt.Figure:
    """
    Create a SHAP-style horizontal bar plot of top features.

    Parameters
    ----------
    importance_df : pd.DataFrame
        Output of :func:`get_top_features`.

    Returns
    -------
    plt.Figure
        Matplotlib figure.
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    sorted_df = importance_df.sort_values("mean_abs_shap", ascending=True)
    ax.barh(sorted_df["feature"], sorted_df["mean_abs_shap"], color="#1E3A5F")
    ax.set_xlabel("Mean |SHAP value|")
    ax.set_title("Top 10 Most Important Features (SHAP)")
    plt.tight_layout()
    return fig


def _shap_waterfall(shap_values_row: np.ndarray, feature_names: list, max_display: int = 10) -> plt.Figure:
    """
    Create a waterfall-like chart for an individual prediction.

    Parameters
    ----------
    shap_values_row : np.ndarray
        SHAP values for a single record.
    feature_names : list
        Feature names.
    max_display : int, default=10
        Maximum features to display.

    Returns
    -------
    plt.Figure
        Matplotlib figure.
    """
    sorted_idx = np.argsort(np.abs(shap_values_row))[::-1][:max_display]
    top_features = [feature_names[i] for i in sorted_idx]
    top_values = shap_values_row[sorted_idx]
    colors = ["#DC3545" if v > 0 else "#28A745" for v in top_values]

    fig, ax = plt.subplots(figsize=(10, 6))
    y_pos = np.arange(len(top_features))
    ax.barh(y_pos, top_values, color=colors)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(top_features)
    ax.invert_yaxis()
    ax.set_xlabel("SHAP value (impact on churn prediction)")
    ax.set_title("Individual Prediction Explanation")
    ax.axvline(0, color="black", linewidth=0.8)
    plt.tight_layout()
    return fig


def render(artifacts: dict, predictions_df: pd.DataFrame) -> None:
    """
    Render the explainability page.

    Parameters
    ----------
    artifacts : dict
        Loaded model artifacts.
    predictions_df : pd.DataFrame
        Predictions dataframe.
    """
    st.title("🔍 Model Explainability (SHAP)")
    st.markdown(
        "Understand what drives churn predictions with global and individual SHAP explanations."
    )

    model = artifacts["model"]
    encoders = artifacts["encoders"]
    scaler = artifacts["scaler"]
    feature_names = artifacts["feature_names"]

    # Re-preprocess full dataset for SHAP analysis
    with st.spinner("Preparing data for SHAP analysis..."):
        preprocessed = preprocess_data(predictions_df, fit=False, save_artifacts=False)
        X = preprocessed["X_full"]

    # Use a sample to keep SHAP fast
    sample_size = min(500, X.shape[0])
    rng = np.random.default_rng(42)
    sample_idx = rng.choice(X.shape[0], size=sample_size, replace=False)
    X_sample = X[sample_idx]

    with st.spinner("Computing SHAP values (this can take a moment)..."):
        shap_values = cached_shap(id(model), model, X_sample, feature_names)

    importance_df = get_top_features(shap_values, feature_names, top_n=10)

    # ------------------------------------------------------------------------
    # Global explanations
    # ------------------------------------------------------------------------
    st.subheader("🌍 Global Feature Importance")
    st.markdown(
        "Aggregated SHAP values across the customer base. Features at the top "
        "have the strongest influence on churn predictions."
    )

    try:
        fig_bar = _shap_bar_plot(importance_df)
        st.pyplot(fig_bar)

        # Save and provide download
        bar_path = REPORTS_DIR / "shap_bar_plot.png"
        fig_bar.savefig(bar_path, dpi=150, bbox_inches="tight")
        with open(bar_path, "rb") as f:
            st.download_button(
                "📥 Download Bar Plot (PNG)",
                data=f.read(),
                file_name="shap_bar_plot.png",
                mime="image/png",
            )
    except Exception as exc:
        st.warning(f"Could not render bar plot: {exc}")
        st.dataframe(importance_df, use_container_width=True)

    st.markdown("---")

    # SHAP summary (beeswarm)
    st.subheader("🐝 SHAP Summary Plot (Beeswarm)")
    st.markdown(
        "Each dot represents a customer. Red indicates high feature values, "
        "blue indicates low values. Position shows impact on churn prediction."
    )
    try:
        fig_summary = _shap_summary_plot(shap_values, X_sample, feature_names)
        st.pyplot(fig_summary)
        summary_path = REPORTS_DIR / "shap_summary_plot.png"
        fig_summary.savefig(summary_path, dpi=150, bbox_inches="tight")
        with open(summary_path, "rb") as f:
            st.download_button(
                "📥 Download Summary Plot (PNG)",
                data=f.read(),
                file_name="shap_summary_plot.png",
                mime="image/png",
            )
    except Exception as exc:
        st.warning(f"Could not render SHAP summary: {exc}")

    st.markdown("---")

    # ------------------------------------------------------------------------
    # Individual explanation
    # ------------------------------------------------------------------------
    st.subheader("👤 Individual Customer Explanation")
    st.markdown(
        "Select a customer ID to see which features drove their churn prediction."
    )

    customer_ids = predictions_df["customerID"].astype(str).tolist()
    selected_id = st.selectbox("Select Customer ID", customer_ids[:200])

    if st.button("🔍 Explain This Customer"):
        try:
            idx = predictions_df[predictions_df["customerID"].astype(str) == selected_id].index[0]
            row_shap = shap_values[np.isin(sample_idx, idx)]
            if row_shap.size == 0:
                # Recompute for this row using the same preprocess
                single_x = X[idx: idx + 1]
                row_shap_full = compute_shap_values(model, single_x, feature_names)
                row_shap = row_shap_full[0]
                feature_values = single_x[0]
            else:
                row_shap = row_shap[0]
                feature_values = X_sample[np.where(sample_idx == idx)[0][0]]

            explanation = explain_individual(
                row_shap, feature_names, feature_values, top_n=5
            )
            st.session_state["last_explanation"] = explanation
            st.success(f"Explanation ready for customer {selected_id}")
        except Exception as exc:
            st.error(f"Could not explain customer: {exc}")

    if "last_explanation" in st.session_state:
        explanation = st.session_state["last_explanation"]

        col_drivers, col_protective = st.columns(2)
        with col_drivers:
            st.markdown("##### 🔴 Top Churn Drivers")
            for idx, driver in enumerate(explanation["drivers"], start=1):
                st.markdown(
                    f"**{idx}. {driver['feature']}**: "
                    f"`+{driver['shap_value']:.3f}` "
                    f"(increases churn likelihood)"
                )
        with col_protective:
            st.markdown("##### 🟢 Protective Factors")
            for idx, factor in enumerate(explanation["protective_factors"], start=1):
                st.markdown(
                    f"**{idx}. {factor['feature']}**: "
                    f"`{factor['shap_value']:.3f}` "
                    f"(decreases churn likelihood)"
                )

        # Waterfall chart
        try:
            fig_wf = _shap_waterfall(
                np.array(
                    [d["shap_value"] for d in explanation["drivers"]]
                    + [f["shap_value"] for f in explanation["protective_factors"]]
                ),
                [d["feature"] for d in explanation["drivers"]]
                + [f["feature"] for f in explanation["protective_factors"]],
            )
            st.pyplot(fig_wf)
        except Exception as exc:
            st.warning(f"Could not render waterfall: {exc}")
