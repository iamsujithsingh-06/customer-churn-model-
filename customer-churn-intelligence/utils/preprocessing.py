"""
Preprocessing module for the Customer Churn Intelligence Platform.

This module provides an end-to-end preprocessing pipeline that:
- Cleans missing values
- Removes duplicate rows
- Detects outliers via the IQR method
- Engineers new business-friendly features
- Encodes categorical variables
- Scales numerical features
- Splits the data into training and test sets (stratified)
- Persists all fitted encoders, scalers, and feature names for inference
"""

from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

from utils.config import (
    FEATURE_NAMES_FILE,
    LABEL_ENCODERS_FILE,
    MODELS_DIR,
    RANDOM_STATE,
    SCALER_FILE,
    TARGET_COLUMN,
    TEST_SIZE,
    ID_COLUMN,
    setup_logger,
)

logger = setup_logger(__name__)

# Feature definitions
NUMERICAL_COLUMNS = ["tenure", "MonthlyCharges", "TotalCharges"]
CATEGORICAL_COLUMNS = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "PhoneService",
    "InternetService",
    "Contract",
    "PaymentMethod",
    "PaperlessBilling",
    "MultipleLines",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]


def _coerce_total_charges(df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert TotalCharges to numeric, coercing errors to NaN.

    Parameters
    ----------
    df : pd.DataFrame
        Input dataframe.

    Returns
    -------
    pd.DataFrame
        Dataframe with numeric TotalCharges.
    """
    df = df.copy()
    if "TotalCharges" in df.columns:
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    return df


def _handle_missing_values(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """
    Handle missing values using type-aware strategies.

    Numerical columns are imputed with the median; categorical columns with
    the mode. Records where the target is missing are dropped.

    Parameters
    ----------
    df : pd.DataFrame
        Input dataframe.

    Returns
    -------
    Tuple[pd.DataFrame, Dict[str, int]]
        Cleaned dataframe and a per-column missing-value count dictionary.
    """
    missing_report: Dict[str, int] = {}
    df = df.copy()
    for col in df.columns:
        missing_count = int(df[col].isna().sum())
        if missing_count > 0:
            missing_report[col] = missing_count
            if df[col].dtype.kind in "biufc":
                df[col] = df[col].fillna(df[col].median())
            else:
                mode_value = df[col].mode()
                if not mode_value.empty:
                    df[col] = df[col].fillna(mode_value.iloc[0])
    # Drop rows missing the target
    if TARGET_COLUMN in df.columns:
        df = df.dropna(subset=[TARGET_COLUMN])
    logger.info(f"Missing value report: {missing_report}")
    return df, missing_report


def _remove_duplicates(df: pd.DataFrame) -> Tuple[pd.DataFrame, int]:
    """
    Remove exact duplicate rows.

    Parameters
    ----------
    df : pd.DataFrame
        Input dataframe.

    Returns
    -------
    Tuple[pd.DataFrame, int]
        Deduplicated dataframe and the number of duplicates removed.
    """
    before = df.shape[0]
    df = df.drop_duplicates().reset_index(drop=True)
    removed = before - df.shape[0]
    if removed > 0:
        logger.info(f"Removed {removed} duplicate rows")
    return df, removed


def _detect_outliers(df: pd.DataFrame, columns: List[str]) -> Dict[str, int]:
    """
    Detect outliers using the IQR method.

    Parameters
    ----------
    df : pd.DataFrame
        Input dataframe.
    columns : List[str]
        Numerical columns to analyze.

    Returns
    -------
    Dict[str, int]
        Dictionary mapping each column to the number of outliers detected.
    """
    outlier_report: Dict[str, int] = {}
    for col in columns:
        if col not in df.columns:
            continue
        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        count = int(((df[col] < lower) | (df[col] > upper)).sum())
        outlier_report[col] = count
    logger.info(f"Outlier report: {outlier_report}")
    return outlier_report


def _engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create engineered features that capture business-relevant patterns.

    Parameters
    ----------
    df : pd.DataFrame
        Input dataframe.

    Returns
    -------
    pd.DataFrame
        Dataframe with additional engineered features.
    """
    df = df.copy()

    if "tenure" in df.columns:
        df["tenure_bin"] = pd.cut(
            df["tenure"],
            bins=[-1, 12, 24, 48, 72],
            labels=["0-12", "13-24", "25-48", "49-72"],
        ).astype(str)

    if "MonthlyCharges" in df.columns:
        df["charge_category"] = pd.cut(
            df["MonthlyCharges"],
            bins=[-1, 35, 70, 100, 200],
            labels=["Low", "Medium", "High", "Premium"],
        ).astype(str)

    if {"tenure", "MonthlyCharges"}.issubset(df.columns):
        df["tenure_x_charges"] = df["tenure"] * df["MonthlyCharges"]

    if {"TotalCharges", "tenure"}.issubset(df.columns):
        df["avg_charge_per_month"] = df["TotalCharges"] / (df["tenure"].replace(0, 1))

    if "Contract" in df.columns:
        df["is_month_to_month"] = (df["Contract"] == "Month-to-month").astype(int)

    if "InternetService" in df.columns:
        df["has_internet"] = (df["InternetService"] != "No").astype(int)

    return df


def _encode_features(
    df: pd.DataFrame, fit: bool = True, encoders: Dict[str, LabelEncoder] = None
) -> Tuple[pd.DataFrame, Dict[str, LabelEncoder]]:
    """
    Label-encode every categorical column.

    Parameters
    ----------
    df : pd.DataFrame
        Input dataframe.
    fit : bool, default=True
        Whether to fit new encoders (training) or reuse existing ones (inference).
    encoders : Optional[Dict[str, LabelEncoder]]
        Existing encoders to reuse if ``fit`` is False.

    Returns
    -------
    Tuple[pd.DataFrame, Dict[str, LabelEncoder]]
        Encoded dataframe and the encoder dictionary.
    """
    df = df.copy()
    if encoders is None:
        encoders = {}

    for col in df.columns:
        if col in [ID_COLUMN, TARGET_COLUMN]:
            continue
        if df[col].dtype == "object" or str(df[col].dtype) == "category":
            if fit:
                le = LabelEncoder()
                df[col] = le.fit_transform(df[col].astype(str))
                encoders[col] = le
            else:
                if col in encoders:
                    le = encoders[col]
                    df[col] = df[col].astype(str).map(
                        lambda val, le=le: (
                            le.transform([val])[0] if val in le.classes_ else -1
                        )
                    )
                else:
                    logger.warning(f"No encoder found for column {col}; skipping.")
    return df, encoders


def _scale_features(
    df: pd.DataFrame,
    feature_columns: List[str],
    fit: bool = True,
    scaler: StandardScaler = None,
) -> Tuple[pd.DataFrame, StandardScaler]:
    """
    Standard-scale the selected feature columns.

    Parameters
    ----------
    df : pd.DataFrame
        Input dataframe.
    feature_columns : List[str]
        Columns to scale.
    fit : bool, default=True
        Whether to fit a new scaler (training) or reuse an existing one.
    scaler : Optional[StandardScaler]
        Existing scaler to reuse if ``fit`` is False.

    Returns
    -------
    Tuple[pd.DataFrame, StandardScaler]
        Scaled dataframe and the scaler instance.
    """
    df = df.copy()
    if scaler is None:
        scaler = StandardScaler()
    if fit:
        df[feature_columns] = scaler.fit_transform(df[feature_columns])
    else:
        df[feature_columns] = scaler.transform(df[feature_columns])
    return df, scaler


def build_preprocessing_report(
    missing_report: Dict[str, int],
    duplicates_removed: int,
    outlier_report: Dict[str, int],
    encoders: Dict[str, LabelEncoder],
) -> Dict:
    """
    Aggregate preprocessing statistics into a structured report.

    Parameters
    ----------
    missing_report : Dict[str, int]
        Missing-value counts.
    duplicates_removed : int
        Number of duplicate rows removed.
    outlier_report : Dict[str, int]
        Outlier counts per numerical column.
    encoders : Dict[str, LabelEncoder]
        Fitted label encoders.

    Returns
    -------
    Dict
        Report dictionary.
    """
    encoding_mappings = {
        col: {str(cls): int(idx) for idx, cls in enumerate(le.classes_)}
        for col, le in encoders.items()
    }
    return {
        "missing_values": missing_report,
        "duplicates_removed": duplicates_removed,
        "outliers_detected": outlier_report,
        "encoding_mappings": encoding_mappings,
    }


def preprocess_data(
    df: pd.DataFrame, fit: bool = True, save_artifacts: bool = True,
    encoders: Optional[Dict[str, LabelEncoder]] = None,
    scaler: Optional[StandardScaler] = None,
) -> Dict:
    """
    Execute the full preprocessing pipeline.

    Parameters
    ----------
    df : pd.DataFrame
        Raw customer churn dataframe.
    fit : bool, default=True
        If True, fit encoders and scalers. If False, load them from disk
        (or use provided ``encoders``/``scaler`` arguments).
    save_artifacts : bool, default=True
        Whether to persist encoders, scaler, and feature names to disk.
    encoders : Optional[Dict[str, LabelEncoder]]
        Pre-loaded label encoders (used when fit=False). If None and fit=False,
        loads from disk.
    scaler : Optional[StandardScaler]
        Pre-loaded scaler (used when fit=False). If None and fit=False, loads
        from disk.

    Returns
    -------
    Dict
        Dictionary containing X_train, X_test, y_train, y_test, encoders,
        scaler, feature_names, and the preprocessing report.
    """
    logger.info(f"Starting preprocessing. fit={fit}, save_artifacts={save_artifacts}")

    df = _coerce_total_charges(df)
    df, missing_report = _handle_missing_values(df)
    df, duplicates_removed = _remove_duplicates(df)
    outlier_report = _detect_outliers(df, NUMERICAL_COLUMNS)
    df = _engineer_features(df)

    if TARGET_COLUMN in df.columns:
        y = df[TARGET_COLUMN].map({"Yes": 1, "No": 0, 1: 1, 0: 0}).astype(int)
    else:
        y = None
        logger.warning("Target column not present; returning X-only preprocessing result.")

    feature_df = df.drop(columns=[TARGET_COLUMN, ID_COLUMN], errors="ignore")

    if fit:
        feature_df, fitted_encoders = _encode_features(feature_df, fit=True)
        encoders = fitted_encoders
    else:
        if encoders is None:
            try:
                encoders = joblib.load(LABEL_ENCODERS_FILE)
            except FileNotFoundError:
                logger.error(f"Missing encoder file: {LABEL_ENCODERS_FILE}")
                raise
        feature_df, _ = _encode_features(feature_df, fit=False, encoders=encoders)

    feature_names = feature_df.columns.tolist()
    numerical_present = [c for c in NUMERICAL_COLUMNS if c in feature_df.columns]

    if fit:
        feature_df, fitted_scaler = _scale_features(feature_df, numerical_present, fit=True)
        scaler = fitted_scaler
    else:
        if scaler is None:
            try:
                scaler = joblib.load(SCALER_FILE)
            except FileNotFoundError:
                logger.error(f"Missing scaler file: {SCALER_FILE}")
                raise
        feature_df, _ = _scale_features(feature_df, numerical_present, fit=False, scaler=scaler)

    X = feature_df.values
    if y is not None:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
        )
    else:
        X_train, X_test, y_train, y_test = X, np.array([]), np.array([]), np.array([])

    if save_artifacts and fit:
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(encoders, LABEL_ENCODERS_FILE)
        joblib.dump(scaler, SCALER_FILE)
        joblib.dump(feature_names, FEATURE_NAMES_FILE)
        logger.info("Saved encoders, scaler, and feature names to disk.")

    report = build_preprocessing_report(
        missing_report, duplicates_removed, outlier_report, encoders
    )

    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "encoders": encoders,
        "scaler": scaler,
        "feature_names": feature_names,
        "report": report,
        "X_full": X,
        "y_full": y.values if y is not None else None,
    }


def preprocess_single_record(record: Dict, encoders: Dict[str, LabelEncoder], scaler: StandardScaler, feature_names: List[str]) -> np.ndarray:
    """
    Preprocess a single customer record for inference.

    Parameters
    ----------
    record : Dict
        Raw feature values for a single customer.
    encoders : Dict[str, LabelEncoder]
        Fitted label encoders.
    scaler : StandardScaler
        Fitted scaler.
    feature_names : List[str]
        List of feature names in the expected order.

    Returns
    -------
    np.ndarray
        Preprocessed feature vector ready for prediction.
    """
    df = pd.DataFrame([record])

    if "TotalCharges" in df.columns:
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
        df["TotalCharges"] = df["TotalCharges"].fillna(0)

    df = _engineer_features(df)
    df, _ = _encode_features(df, fit=False, encoders=encoders)

    for feature in feature_names:
        if feature not in df.columns:
            df[feature] = 0

    df = df[feature_names]
    numerical_present = [c for c in NUMERICAL_COLUMNS if c in df.columns]
    df[numerical_present] = scaler.transform(df[numerical_present])
    return df.values
