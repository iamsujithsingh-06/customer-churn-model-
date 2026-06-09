"""
Prediction module for the Customer Churn Intelligence Platform.

This module exposes a high-level prediction interface used by the Streamlit
prediction page. It handles:
- Preprocessing a single customer record
- Producing a churn prediction and probability
- Mapping the probability to a human-readable risk level
"""

from typing import Dict, Tuple

import numpy as np
import pandas as pd

from utils.config import (
    HIGH_RISK_THRESHOLD,
    LOW_RISK_THRESHOLD,
    MEDIUM_RISK_THRESHOLD,
    setup_logger,
)
from utils.preprocessing import preprocess_single_record

logger = setup_logger(__name__)


def _classify_risk(probability: float) -> Tuple[str, str, str]:
    """
    Map a churn probability to a risk level.

    Parameters
    ----------
    probability : float
        Churn probability in [0, 1].

    Returns
    -------
    Tuple[str, str, str]
        Risk label, emoji, and CSS-style color.
    """
    if probability >= HIGH_RISK_THRESHOLD:
        return "HIGH RISK", "🔴", "#DC3545"
    if probability >= LOW_RISK_THRESHOLD:
        return "MEDIUM RISK", "🟡", "#FFC107"
    return "LOW RISK", "🟢", "#28A745"


def predict_churn(record: Dict, artifacts: Dict) -> Dict:
    """
    Predict churn for a single customer record.

    Parameters
    ----------
    record : Dict
        Dictionary of customer features.
    artifacts : Dict
        Loaded model artifacts (model, encoders, scaler, feature_names).

    Returns
    -------
    Dict
        Prediction result with probability, label, and risk metadata.
    """
    model = artifacts["model"]
    encoders = artifacts["encoders"]
    scaler = artifacts["scaler"]
    feature_names = artifacts["feature_names"]

    processed = preprocess_single_record(record, encoders, scaler, feature_names)
    probability = float(model.predict_proba(processed)[0, 1])
    prediction = int(model.predict(processed)[0])
    risk_label, risk_emoji, risk_color = _classify_risk(probability)

    return {
        "churn_prediction": "Yes" if prediction == 1 else "No",
        "churn_probability": round(probability, 4),
        "churn_probability_pct": round(probability * 100, 2),
        "retain_probability_pct": round((1 - probability) * 100, 2),
        "risk_level": risk_label,
        "risk_emoji": risk_emoji,
        "risk_color": risk_color,
    }


def predict_batch(df: pd.DataFrame, artifacts: Dict) -> pd.DataFrame:
    """
    Run churn prediction across an entire dataframe.

    Parameters
    ----------
    df : pd.DataFrame
        Customer dataframe.
    artifacts : Dict
        Loaded model artifacts (model, encoders, scaler, feature_names).

    Returns
    -------
    pd.DataFrame
        Dataframe augmented with churn predictions and risk levels.
    """
    model = artifacts.get("model")
    if model is None:
        logger.error("predict_batch called with no model in artifacts.")
        result_df = df.copy().reset_index(drop=True)
        result_df["churn_probability"] = 0.0
        result_df["churn_prediction"] = "No"
        result_df["risk_level"] = "LOW RISK"
        return result_df

    encoders = artifacts.get("encoders", {})
    scaler = artifacts.get("scaler")
    feature_names = artifacts.get("feature_names", [])

    from utils.preprocessing import preprocess_data

    preprocessed = preprocess_data(
        df, fit=False, save_artifacts=False,
        encoders=encoders, scaler=scaler,
    )
    X = preprocessed["X_full"]
    probabilities = model.predict_proba(X)[:, 1]
    predictions = model.predict(X)

    result_df = df.copy().reset_index(drop=True)
    result_df["churn_probability"] = probabilities
    result_df["churn_prediction"] = np.where(predictions == 1, "Yes", "No")
    result_df["risk_level"] = result_df["churn_probability"].apply(
        lambda p: _classify_risk(float(p))[0]
    )
    return result_df
