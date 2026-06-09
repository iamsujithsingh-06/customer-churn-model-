"""
Configuration module for the Customer Churn Intelligence Platform.

This module centralizes all configuration parameters used across the application,
including file paths, model hyperparameters, dataset URLs, and risk thresholds.
"""

from pathlib import Path
import logging
import os

# =============================================================================
# Project Paths
# =============================================================================
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
ASSETS_DIR = PROJECT_ROOT / "assets"
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"
PAGES_DIR = PROJECT_ROOT / "pages"

# Create directories if they don't exist
for directory in [DATA_DIR, MODELS_DIR, REPORTS_DIR, ASSETS_DIR, NOTEBOOKS_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

# =============================================================================
# Dataset Configuration
# =============================================================================
DATASET_FILENAME = "telecom_churn.csv"
DATASET_PATH = DATA_DIR / DATASET_FILENAME

# Primary dataset source - GitHub raw URL (Telco Customer Churn dataset)
GITHUB_DATASET_URL = (
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
    "master/data/Telco-Customer-Churn.csv"
)

# Alternative GitHub mirror
GITHUB_DATASET_MIRROR = (
    "https://raw.githubusercontent.com/andregr/data-science-portfolio/"
    "main/datasets/telco-customer-churn.csv"
)

# Kaggle dataset identifier
KAGGLE_DATASET = "blastchar/telco-customer-churn"

# Required columns for validation
REQUIRED_COLUMNS = [
    "customerID",
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "tenure",
    "PhoneService",
    "InternetService",
    "Contract",
    "PaymentMethod",
    "MonthlyCharges",
    "TotalCharges",
    "Churn",
]

# =============================================================================
# Model Configuration
# =============================================================================
TARGET_COLUMN = "Churn"
ID_COLUMN = "customerID"
TEST_SIZE = 0.2
RANDOM_STATE = 42
CV_FOLDS = 5
N_ITER_SEARCH = 20

# Model artifacts
MODEL_FILE = MODELS_DIR / "best_model.pkl"
SCALER_FILE = MODELS_DIR / "scaler.pkl"
LABEL_ENCODERS_FILE = MODELS_DIR / "label_encoders.pkl"
FEATURE_NAMES_FILE = MODELS_DIR / "feature_names.pkl"
MODEL_METADATA_FILE = MODELS_DIR / "model_metadata.pkl"

# =============================================================================
# Risk Stratification Thresholds
# =============================================================================
LOW_RISK_THRESHOLD = 0.40
MEDIUM_RISK_THRESHOLD = 0.70
HIGH_RISK_THRESHOLD = 0.80

# =============================================================================
# Hyperparameter Search Spaces
# =============================================================================
LOGISTIC_REGRESSION_PARAMS = {
    "C": [0.01, 0.1, 1.0, 10.0, 100.0],
    "solver": ["liblinear", "saga", "lbfgs"],
    "max_iter": [100, 200, 500, 1000],
}

RANDOM_FOREST_PARAMS = {
    "n_estimators": [100, 200, 300, 500],
    "max_depth": [None, 10, 20, 30, 50],
    "min_samples_split": [2, 5, 10],
    "min_samples_leaf": [1, 2, 4],
}

GRADIENT_BOOSTING_PARAMS = {
    "learning_rate": [0.01, 0.05, 0.1, 0.2],
    "max_depth": [3, 5, 7, 10],
    "n_estimators": [100, 200, 300],
    "subsample": [0.8, 0.9, 1.0],
}

XGBOOST_PARAMS = {
    "learning_rate": [0.01, 0.05, 0.1, 0.2],
    "max_depth": [3, 5, 7, 10],
    "n_estimators": [100, 200, 300],
    "colsample_bytree": [0.7, 0.8, 0.9, 1.0],
    "subsample": [0.8, 0.9, 1.0],
}

# =============================================================================
# Segmentation Configuration
# =============================================================================
N_CLUSTERS = 4
SEGMENT_LABELS = {
    0: "Loyal Customers",
    1: "At-Risk Customers",
    2: "Premium Customers",
    3: "New Customers",
}

# =============================================================================
# Theme / UI Configuration
# =============================================================================
PRIMARY_COLOR = "#1E3A5F"
SECONDARY_COLOR = "#4A90E2"
SUCCESS_COLOR = "#28A745"
WARNING_COLOR = "#FFC107"
DANGER_COLOR = "#DC3545"
BACKGROUND_COLOR = "#F8F9FA"
TEXT_COLOR = "#212529"

# =============================================================================
# Logging Configuration
# =============================================================================
LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")


def setup_logger(name: str) -> logging.Logger:
    """
    Configure and return a logger with the specified name.

    Parameters
    ----------
    name : str
        Name of the logger (typically __name__ of the calling module).

    Returns
    -------
    logging.Logger
        Configured logger instance.
    """
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter(LOG_FORMAT))
        logger.addHandler(handler)
        logger.setLevel(LOG_LEVEL)
    return logger
