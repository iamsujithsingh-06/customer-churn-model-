"""
Retention recommendation engine for the Customer Churn Intelligence Platform.

This module maps churn probability to actionable retention plays and estimates
the revenue impact of each recommendation.
"""

from typing import Dict, List

import pandas as pd

from utils.config import (
    HIGH_RISK_THRESHOLD,
    LOW_RISK_THRESHOLD,
    MEDIUM_RISK_THRESHOLD,
    setup_logger,
)

logger = setup_logger(__name__)


# Risk-tier recommendations and expected retention rates
RECOMMENDATION_TIERS = {
    "critical": {
        "threshold": 0.80,
        "title": "Critical Retention Action",
        "actions": [
            "20% Discount on next 3 months",
            "Upgrade to Annual Plan with waived fees",
            "Dedicated Account Manager outreach",
            "Personal phone call from retention team",
        ],
        "rationale": (
            "Churn probability exceeds 80%. Immediate, high-touch intervention "
            "is required to avoid losing this customer."
        ),
        "expected_retention_uplift": 0.50,
    },
    "high": {
        "threshold": 0.60,
        "title": "Targeted Retention Campaign",
        "actions": [
            "Personalized offer (10% off or free premium feature for 2 months)",
            "Concierge onboarding / technical support session",
            "Free upgrade to premium features (1-month trial)",
        ],
        "rationale": (
            "Churn probability between 60% and 80%. A targeted, personalized "
            "campaign can recover the majority of these customers."
        ),
        "expected_retention_uplift": 0.35,
    },
    "medium": {
        "threshold": 0.40,
        "title": "Loyalty Program Engagement",
        "actions": [
            "Enroll in Loyalty Program",
            "Service upgrade at discounted rate",
            "Quarterly satisfaction check-in",
        ],
        "rationale": (
            "Churn probability between 40% and 60%. Proactive engagement and "
            "loyalty benefits can stabilize the relationship."
        ),
        "expected_retention_uplift": 0.20,
    },
    "low": {
        "threshold": 0.0,
        "title": "Growth & Upsell Opportunity",
        "actions": [
            "Recommend premium add-ons",
            "Cross-sell complementary services",
            "Invite to referral program",
        ],
        "rationale": (
            "Churn probability below 40%. These loyal customers are ideal "
            "candidates for revenue expansion."
        ),
        "expected_retention_uplift": 0.05,
    },
}


def _resolve_tier(probability: float) -> str:
    """
    Map a churn probability to a recommendation tier name.

    Parameters
    ----------
    probability : float
        Churn probability in [0, 1].

    Returns
    -------
    str
        One of 'critical', 'high', 'medium', 'low'.
    """
    if probability >= RECOMMENDATION_TIERS["critical"]["threshold"]:
        return "critical"
    if probability >= RECOMMENDATION_TIERS["high"]["threshold"]:
        return "high"
    if probability >= RECOMMENDATION_TIERS["medium"]["threshold"]:
        return "medium"
    return "low"


def get_recommendations(probability: float) -> Dict:
    """
    Generate retention recommendations for a single customer.

    Parameters
    ----------
    probability : float
        Churn probability in [0, 1].

    Returns
    -------
    Dict
        Recommendation details including tier, title, actions, rationale,
        and expected retention uplift.
    """
    tier_name = _resolve_tier(probability)
    tier = RECOMMENDATION_TIERS[tier_name]
    return {
        "tier": tier_name,
        "title": tier["title"],
        "actions": tier["actions"],
        "rationale": tier["rationale"],
        "expected_retention_uplift": tier["expected_retention_uplift"],
        "churn_probability": round(float(probability), 4),
    }


def get_batch_recommendations(df_with_predictions: pd.DataFrame) -> pd.DataFrame:
    """
    Apply the recommendation engine across an entire dataframe of customers
    with predicted churn probabilities.

    Parameters
    ----------
    df_with_predictions : pd.DataFrame
        Dataframe with at least a 'churn_probability' column. Optional
        'MonthlyCharges' is used to estimate revenue impact.

    Returns
    -------
    pd.DataFrame
        Dataframe augmented with tier, recommendation, and revenue impact.
    """
    work = df_with_predictions.copy()
    if "churn_probability" not in work.columns:
        raise ValueError("Dataframe must contain a 'churn_probability' column.")

    recs = work["churn_probability"].apply(get_recommendations)
    work["recommendation_tier"] = recs.apply(lambda r: r["tier"])
    work["recommendation_title"] = recs.apply(lambda r: r["title"])
    work["recommendation_actions"] = recs.apply(lambda r: " | ".join(r["actions"]))
    work["expected_retention_uplift"] = recs.apply(lambda r: r["expected_retention_uplift"])

    if "MonthlyCharges" in work.columns:
        work["estimated_revenue_impact"] = (
            work["MonthlyCharges"] * work["expected_retention_uplift"] * 12
        ).round(2)
    else:
        work["estimated_revenue_impact"] = 0.0

    return work
