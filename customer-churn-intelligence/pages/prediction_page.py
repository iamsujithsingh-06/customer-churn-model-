"""
Customer Prediction page for the Customer Churn Intelligence Platform.

Accepts a customer profile, predicts churn, and provides recommendations.
"""

from typing import Dict, Tuple

import pandas as pd
import streamlit as st

from utils.config import setup_logger
from utils.prediction import predict_churn
from utils.recommendations import get_recommendations

logger = setup_logger(__name__)


def _build_input_form() -> Tuple[Dict, bool]:
    """
    Render the Streamlit form for capturing customer input.

    Returns
    -------
    Dict
        Dictionary of customer input features.
    """
    with st.form("customer_input_form"):
        st.markdown("##### Customer Demographics")
        col1, col2, col3 = st.columns(3)
        with col1:
            gender = st.selectbox("Gender", ["Male", "Female"])
            senior_citizen = st.selectbox("Senior Citizen", ["No", "Yes"])
        with col2:
            partner = st.selectbox("Partner", ["No", "Yes"])
            dependents = st.selectbox("Dependents", ["No", "Yes"])
        with col3:
            tenure = st.slider("Tenure (months)", min_value=0, max_value=72, value=12)

        st.markdown("##### Service Information")
        col4, col5, col6 = st.columns(3)
        with col4:
            phone_service = st.selectbox("Phone Service", ["Yes", "No"])
            internet_service = st.selectbox(
                "Internet Service", ["DSL", "Fiber optic", "No"]
            )
        with col5:
            contract = st.selectbox(
                "Contract",
                ["Month-to-month", "One year", "Two year"],
            )
            payment_method = st.selectbox(
                "Payment Method",
                [
                    "Electronic check",
                    "Mailed check",
                    "Bank transfer (automatic)",
                    "Credit card (automatic)",
                ],
            )
        with col6:
            monthly_charges = st.number_input(
                "Monthly Charges ($)",
                min_value=0.0,
                max_value=150.0,
                value=65.0,
                step=0.5,
            )
            total_charges = st.number_input(
                "Total Charges ($)",
                min_value=0.0,
                max_value=10000.0,
                value=float(monthly_charges * tenure),
                step=10.0,
            )

        submitted = st.form_submit_button("🔮 Predict Churn", use_container_width=True)

    record = {
        "gender": gender,
        "SeniorCitizen": 1 if senior_citizen == "Yes" else 0,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone_service,
        "InternetService": internet_service,
        "Contract": contract,
        "PaymentMethod": payment_method,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges,
    }
    return record, submitted


def _render_prediction_card(result: Dict) -> None:
    """
    Render the visual prediction result card.

    Parameters
    ----------
    result : Dict
        Output of :func:`utils.prediction.predict_churn`.
    """
    risk_label = result["risk_level"]
    risk_color = result["risk_color"]
    risk_emoji = result["risk_emoji"]
    churn_pct = result["churn_probability_pct"]
    retain_pct = result["retain_probability_pct"]
    prediction = result["churn_prediction"]

    st.markdown(
        f"""
        <div style="background: white; border-radius: 16px; padding: 2rem;
                    box-shadow: 0 8px 32px rgba(0,0,0,0.08); border: 1px solid #E2E8F0;">
            <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 1.5rem;">
                <div>
                    <div style="color: #718096; font-size: 0.9rem; margin-bottom: 0.25rem;">Prediction</div>
                    <div style="font-size: 2rem; font-weight: 700; color: #1A202C;">
                        Churn: {prediction}
                    </div>
                </div>
                <div style="background: {risk_color}1A; color: {risk_color};
                            padding: 0.5rem 1.25rem; border-radius: 999px; font-weight: 700;">
                    {risk_emoji} {risk_label}
                </div>
            </div>
            <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 1.5rem;">
                <div>
                    <div style="color: #718096; font-size: 0.85rem;">Churn Probability</div>
                    <div style="font-size: 2.2rem; font-weight: 700; color: {risk_color};">
                        {churn_pct:.1f}%
                    </div>
                </div>
                <div>
                    <div style="color: #718096; font-size: 0.85rem;">Retention Probability</div>
                    <div style="font-size: 2.2rem; font-weight: 700; color: #28A745;">
                        {retain_pct:.1f}%
                    </div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_recommendation_card(probability: float) -> None:
    """
    Render retention recommendations for the predicted customer.

    Parameters
    ----------
    probability : float
        Churn probability in [0, 1].
    """
    rec = get_recommendations(probability)
    st.markdown("---")
    st.subheader(f"💡 Recommended Actions — {rec['title']}")
    st.info(rec["rationale"])
    for action in rec["actions"]:
        st.markdown(f"- ✅ {action}")
    st.metric(
        "Expected Retention Uplift",
        f"{rec['expected_retention_uplift']*100:.0f}%",
    )


def _render_similar_customers(predictions_df: pd.DataFrame, record: Dict) -> None:
    st.markdown("---")
    st.subheader("👥 Similar Customers (Context)")
    try:
        similar = predictions_df.copy()
        if "Contract" in record and "Contract" in similar.columns:
            similar = similar[similar["Contract"] == record["Contract"]]
        if "InternetService" in record and "InternetService" in similar.columns:
            similar = similar[similar["InternetService"] == record["InternetService"]]
        similar = similar.sort_values("churn_probability", ascending=False).head(5)
        if similar.empty:
            similar = predictions_df.sort_values("churn_probability", ascending=False).head(5)
        cols = [c for c in ["customerID", "Contract", "tenure", "MonthlyCharges", "churn_probability", "risk_level"] if c in similar.columns]
        similar_display = similar[cols].copy()
        if "churn_probability" in similar_display.columns:
            similar_display["churn_probability"] = (similar_display["churn_probability"] * 100).round(2)
        st.dataframe(similar_display, use_container_width=True)
    except Exception as exc:
        st.warning(f"Could not load similar customers: {exc}")


def render(artifacts: dict, predictions_df: pd.DataFrame) -> None:
    """
    Render the customer prediction page.

    Parameters
    ----------
    artifacts : dict
        Loaded model artifacts.
    predictions_df : pd.DataFrame
        Full predictions dataframe.
    """
    st.title("🔮 Customer Churn Prediction")
    st.markdown(
        "Enter customer attributes to predict churn risk and get retention recommendations."
    )

    record, submitted = _build_input_form()

    if submitted:
        try:
            with st.spinner("Analyzing customer profile..."):
                result = predict_churn(record, artifacts)
            st.session_state["last_prediction"] = result
            st.session_state["last_record"] = record
            st.success("Prediction generated successfully!")
        except Exception as exc:
            st.error(f"Prediction failed: {exc}")
            return

    if "last_prediction" in st.session_state:
        st.markdown("---")
        st.subheader("📋 Prediction Result")
        try:
            _render_prediction_card(st.session_state["last_prediction"])
        except Exception as exc:
            st.error(f"Could not render prediction result: {exc}")
        try:
            _render_recommendation_card(st.session_state["last_prediction"]["churn_probability"])
        except Exception as exc:
            st.warning(f"Could not render recommendations: {exc}")
        try:
            _render_similar_customers(predictions_df, st.session_state.get("last_record", {}))
        except Exception as exc:
            st.warning(f"Could not render similar customers: {exc}")

        # Export
        st.markdown("---")
        st.subheader("📥 Export This Prediction")
        try:
            last_record = st.session_state.get("last_record", {})
            last_pred = st.session_state["last_prediction"]
            export_df = pd.DataFrame([{**last_record, **last_pred}])
            csv = export_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                "Download Prediction (CSV)",
                data=csv,
                file_name="single_customer_prediction.csv",
                mime="text/csv",
                use_container_width=True,
            )
        except Exception as exc:
            st.warning(f"Could not export prediction: {exc}")
