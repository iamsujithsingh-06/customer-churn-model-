"""
Customer Churn Intelligence & Retention Platform - Main Application Entry Point.

This script launches the multi-page Streamlit dashboard. It handles:
- Auto dataset acquisition
- Auto model training (if not already persisted)
- Loading pre-trained models
- Rendering the sidebar navigation and routing to individual pages
"""

import os
import sys
import time
from pathlib import Path

import pandas as pd
import streamlit as st

# Ensure project root is on the Python path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.config import (
    BACKGROUND_COLOR,
    PRIMARY_COLOR,
    SECONDARY_COLOR,
    setup_logger,
)
from utils.dataset_loader import get_dataset_info, load_dataset
from utils.model_training import (
    _enforce_metric_keys,
    load_model_artifacts,
    model_exists,
    run_full_training_pipeline,
)
from utils.preprocessing import preprocess_data
from utils.prediction import predict_batch

logger = setup_logger(__name__)

# =============================================================================
# Streamlit Page Configuration
# =============================================================================
st.set_page_config(
    page_title="Customer Churn Intelligence Platform",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS
st.markdown(
    f"""
    <style>
        .main-header {{
            color: {PRIMARY_COLOR};
            font-size: 2.4rem;
            font-weight: 700;
            margin-bottom: 0.25rem;
        }}
        .sub-header {{
            color: #4A5568;
            font-size: 1.05rem;
            margin-bottom: 2rem;
        }}
        .kpi-card {{
            background: linear-gradient(135deg, {PRIMARY_COLOR} 0%, {SECONDARY_COLOR} 100%);
            color: white;
            padding: 1.2rem;
            border-radius: 12px;
            box-shadow: 0 4px 16px rgba(0,0,0,0.12);
        }}
        .kpi-label {{
            font-size: 0.85rem;
            opacity: 0.85;
            margin-bottom: 0.4rem;
        }}
        .kpi-value {{
            font-size: 1.8rem;
            font-weight: 700;
        }}
        .stButton>button {{
            background-color: {PRIMARY_COLOR};
            color: white;
            border-radius: 8px;
            font-weight: 600;
        }}
        .stButton>button:hover {{
            background-color: {SECONDARY_COLOR};
            color: white;
        }}
        section[data-testid="stSidebar"] {{
            background-color: {BACKGROUND_COLOR};
        }}
        .risk-pill {{
            display: inline-block;
            padding: 0.25rem 0.8rem;
            border-radius: 999px;
            font-weight: 700;
            font-size: 0.85rem;
        }}
    </style>
    """,
    unsafe_allow_html=True,
)


# =============================================================================
# Cached resource loaders
# =============================================================================
@st.cache_data(show_spinner="Loading dataset...")
def cached_load_dataset() -> pd.DataFrame:
    """
    Load the dataset with caching to avoid repeat downloads.

    Returns
    -------
    pd.DataFrame
        Customer churn dataframe.
    """
    return load_dataset()


@st.cache_resource(show_spinner="Loading model artifacts...")
def cached_load_artifacts() -> dict:
    """
    Load persisted model artifacts with caching.

    Returns
    -------
    dict
        Loaded artifacts dictionary.
    """
    return load_model_artifacts()


def _train_models(df: pd.DataFrame) -> dict:
    """
    Train models end-to-end and cache the artifacts.

    Parameters
    ----------
    df : pd.DataFrame
        Raw dataset.

    Returns
    -------
    dict
        Training results dictionary (with defensive defaults).
    """
    preprocessed = preprocess_data(df, fit=True, save_artifacts=True)
    try:
        result = run_full_training_pipeline(
            preprocessed["X_train"],
            preprocessed["y_train"],
            preprocessed["X_test"],
            preprocessed["y_test"],
            preprocessed["encoders"],
            preprocessed["scaler"],
            preprocessed["feature_names"],
        )
    except Exception as exc:
        logger.error(f"Training pipeline failed: {exc}")
        # Return a defensive stub so the rest of the app doesn't crash.
        result = {
            "comparison_df": None,
            "best_model": None,
            "best_model_name": "Unknown",
            "metrics": _enforce_metric_keys({}),
            "best_params": {},
        }
    return result


def ensure_artifacts(df: pd.DataFrame) -> dict:
    """
    Make sure model artifacts are available, training if necessary.
    Never crashes — returns stub artifacts on failure with a Streamlit warning.

    Parameters
    ----------
    df : pd.DataFrame
        Raw dataset.

    Returns
    -------
    dict
        Loaded artifacts (or stub artifacts if training fails).
    """
    if not model_exists():
        with st.spinner("Training churn model (first run)... This may take a minute."):
            start = time.time()
            result = _train_models(df)
            elapsed = time.time() - start
            if model_exists():
                st.success(f"Model trained successfully in {elapsed:.1f}s")
            else:
                logger.error(f"Training completed in {elapsed:.1f}s but artifacts are still missing.")
                logger.error(f"Result keys: {list(result.keys()) if isinstance(result, dict) else 'N/A'}")
                logger.error(f"Best model: {result.get('best_model_name', 'N/A') if isinstance(result, dict) else 'N/A'}")
                st.warning(
                    "Model training did not produce usable artifacts. "
                    "The app will run with limited functionality. "
                    "Check the error logs for details."
                )

    artifacts = cached_load_artifacts()
    if artifacts.get("model") is None:
        st.warning(
            "No trained model available. Prediction and risk analysis features "
            "will use fallback values. Upload a dataset or retrain via the sidebar."
        )
    return artifacts


def render_sidebar() -> tuple:
    """
    Render the application sidebar and return the selected page.

    Returns
    -------
    str
        Selected page identifier.
    """
    with st.sidebar:
        st.markdown(
            f"""
            <div style="text-align: center; padding: 1rem 0;">
                <div style="font-size: 2.5rem;">📊</div>
                <div style="font-weight: 700; color: {PRIMARY_COLOR}; font-size: 1.15rem;">
                    Churn Intelligence
                </div>
                <div style="color: #718096; font-size: 0.8rem;">Retention Platform v1.0</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.divider()

        page = st.radio(
            "Navigation",
            options=[
                "Executive Dashboard",
                "Customer Prediction",
                "Analytics",
                "Explainability",
                "Retention Center",
            ],
            label_visibility="collapsed",
        )

        st.divider()
        st.markdown("##### ⚙️ Settings")

        uploaded_file = st.file_uploader(
            "Upload custom dataset (CSV)",
            type=["csv"],
            help="If you have your own Telco churn dataset, upload it here.",
        )

        if st.button("🔄 Retrain Model", use_container_width=True):
            try:
                with st.spinner("Retraining model..."):
                    _train_models(st.session_state["raw_df"])
                st.success("Model retrained successfully!")
                st.cache_resource.clear()
                st.cache_data.clear()
                st.session_state.pop("predictions_df", None)
                st.session_state["_needs_recompute"] = True
                st.rerun()
            except Exception as exc:
                st.error(f"Retraining failed: {exc}")

        st.divider()
        st.markdown(
            """
            <div style="font-size: 0.75rem; color: #718096; text-align: center;">
                Built with ❤️ using Streamlit<br>
                © 2024 Churn Intelligence
            </div>
            """,
            unsafe_allow_html=True,
        )
    return page, uploaded_file


def main() -> None:
    """
    Main application entry point.
    """
    page, uploaded_file = render_sidebar()

    st.markdown(
        '<p class="main-header">📊 Customer Churn Intelligence & Retention Platform</p>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<p class="sub-header">Predict, explain, and prevent customer churn with AI-driven analytics.</p>',
        unsafe_allow_html=True,
    )

    # Load dataset (with upload override)
    if uploaded_file is not None:
        st.session_state["uploaded_file"] = uploaded_file
    uploaded = st.session_state.get("uploaded_file")

    try:
        if uploaded is not None:
            # Uploaded file - load directly (no cache, one-time per session)
            df = load_dataset(uploaded_file=uploaded)
        else:
            df = cached_load_dataset()
    except Exception as exc:
        st.error(
            f"""
            **Dataset could not be loaded.**  
            {exc}  
            
            **Remediation steps:**
            1. Upload the Telco Customer Churn CSV via the sidebar uploader.
            2. Make sure the file contains all required columns:
               `customerID`, `gender`, `SeniorCitizen`, `Partner`, `Dependents`,
               `tenure`, `PhoneService`, `InternetService`, `Contract`,
               `PaymentMethod`, `MonthlyCharges`, `TotalCharges`, `Churn`.
            """
        )
        st.stop()

    st.session_state["raw_df"] = df
    st.session_state["dataset_info"] = get_dataset_info(df)

    # Ensure model artifacts
    artifacts = ensure_artifacts(df)
    st.session_state["artifacts"] = artifacts

    # Compute batch predictions if not already in session state
    if "predictions_df" not in st.session_state:
        with st.spinner("Generating churn predictions for the customer base..."):
            try:
                st.session_state["predictions_df"] = predict_batch(df, artifacts)
            except Exception as exc:
                st.error(f"Batch prediction failed: {exc}")
                st.stop()
    elif st.session_state.get("_needs_recompute", False):
        with st.spinner("Generating churn predictions for the customer base..."):
            try:
                st.session_state["predictions_df"] = predict_batch(df, artifacts)
                st.session_state["_needs_recompute"] = False
            except Exception as exc:
                st.error(f"Batch prediction failed: {exc}")
                st.session_state["_needs_recompute"] = False
                st.stop()
    predictions_df = st.session_state["predictions_df"]

    # Route to selected page
    try:
        if page == "Executive Dashboard":
            from pages import dashboard
            dashboard.render(predictions_df, st.session_state["dataset_info"])
        elif page == "Customer Prediction":
            from pages import prediction_page
            prediction_page.render(artifacts, predictions_df)
        elif page == "Analytics":
            from pages import analytics
            analytics.render(df, predictions_df)
        elif page == "Explainability":
            from pages import explainability_page
            explainability_page.render(artifacts, predictions_df)
        elif page == "Retention Center":
            from pages import retention_center
            retention_center.render(predictions_df)
    except Exception as exc:
        st.error(f"An unexpected error occurred while rendering this page: {exc}")
        logger.exception("Page render failed")


if __name__ == "__main__":
    main()
