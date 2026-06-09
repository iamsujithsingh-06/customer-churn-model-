"""
Dataset loader module for the Customer Churn Intelligence Platform.

This module handles automatic dataset acquisition through multiple channels:
1. Local data directory (preferred if file exists)
2. GitHub raw URL download
3. Kaggle API download (if credentials are configured)
4. Streamlit file upload fallback (handled in app.py)
"""

from pathlib import Path
from typing import Optional, Tuple

import pandas as pd
import requests

from utils.config import (
    DATASET_PATH,
    GITHUB_DATASET_URL,
    GITHUB_DATASET_MIRROR,
    KAGGLE_DATASET,
    REQUIRED_COLUMNS,
    DATA_DIR,
    setup_logger,
)

logger = setup_logger(__name__)

# Columns that must be numeric after loading
_NUMERIC_COLUMNS = ["tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen"]


def _clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """
    Coerce all expected-numeric columns to float/int and fill NaN values.

    The real Telco Customer Churn CSV stores TotalCharges as a string that
    contains a blank space (" ") for customers with tenure == 0.  Pandas
    therefore reads the column as ``object`` dtype.  Any downstream call to
    ``.mean()``, ``.sum()``, or sklearn/plotly will raise:

        TypeError: Could not convert string to numeric

    This function fixes that by:
    1. Converting all numeric columns with ``pd.to_numeric(errors="coerce")``
       so non-parseable strings become NaN.
    2. Filling NaN with the column median (or 0 if median itself is NaN).

    Parameters
    ----------
    df : pd.DataFrame
        Raw dataset just loaded from CSV.

    Returns
    -------
    pd.DataFrame
        Dataset with all numeric columns properly typed and no NaN in them.
    """
    df = df.copy()

    # Log dtypes before coercion so the developer can see the raw state
    logger.info("DataFrame dtypes BEFORE numeric coercion:\n%s", df.dtypes.to_string())

    for col in _NUMERIC_COLUMNS:
        if col not in df.columns:
            continue
        # Coerce: spaces / empty strings become NaN
        df[col] = pd.to_numeric(df[col], errors="coerce")
        n_missing = int(df[col].isna().sum())
        if n_missing > 0:
            median_val = df[col].median()
            fill_val = float(median_val) if not pd.isna(median_val) else 0.0
            df[col] = df[col].fillna(fill_val)
            logger.info(
                "Column '%s': coerced %d NaN values → filled with median %.4f",
                col, n_missing, fill_val,
            )

    logger.info("DataFrame dtypes AFTER numeric coercion:\n%s", df.dtypes.to_string())
    return df


def _validate_dataset(df: pd.DataFrame) -> Tuple[bool, str]:
    """
    Validate that the dataset contains all required columns.

    Parameters
    ----------
    df : pd.DataFrame
        Dataset to validate.

    Returns
    -------
    Tuple[bool, str]
        A tuple containing a boolean flag and a descriptive message.
    """
    missing_columns = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_columns:
        message = (
            f"Dataset is missing required columns: {missing_columns}. "
            f"Expected columns: {REQUIRED_COLUMNS}"
        )
        logger.error(message)
        return False, message
    logger.info(f"Dataset validation passed. Shape: {df.shape}")
    return True, "Dataset validation passed."


def _download_from_github(url: str) -> Optional[pd.DataFrame]:
    """
    Attempt to download a CSV dataset from a GitHub raw URL.

    Parameters
    ----------
    url : str
        The GitHub raw URL of the dataset.

    Returns
    -------
    Optional[pd.DataFrame]
        DataFrame containing the dataset, or None if download failed.
    """
    try:
        logger.info(f"Attempting to download dataset from: {url}")
        response = requests.get(url, timeout=30)
        response.raise_for_status()

        from io import StringIO
        df = pd.read_csv(StringIO(response.text))
        logger.info(f"Successfully downloaded dataset. Shape: {df.shape}")
        return df
    except Exception as exc:
        logger.warning(f"Failed to download from {url}: {exc}")
        return None


def _download_from_kaggle() -> Optional[pd.DataFrame]:
    """
    Attempt to download the dataset using the Kaggle API.

    Returns
    -------
    Optional[pd.DataFrame]
        DataFrame containing the dataset, or None if download failed.
    """
    try:
        logger.info("Attempting to download dataset from Kaggle")
        import kaggle
        kaggle.api.authenticate()
        download_path = DATA_DIR / "kaggle_download"
        download_path.mkdir(parents=True, exist_ok=True)
        kaggle.api.dataset_download_files(
            KAGGLE_DATASET,
            path=str(download_path),
            unzip=True,
        )
        # Find the CSV file
        csv_files = list(download_path.glob("*.csv"))
        if csv_files:
            df = pd.read_csv(csv_files[0])
            logger.info(f"Successfully downloaded from Kaggle. Shape: {df.shape}")
            return df
        logger.warning("Kaggle download did not produce any CSV files.")
        return None
    except Exception as exc:
        logger.warning(f"Kaggle download failed: {exc}")
        return None


def _save_dataset(df: pd.DataFrame, path: Path) -> None:
    """
    Persist the dataset to the specified local path.

    Parameters
    ----------
    df : pd.DataFrame
        Dataset to save.
    path : Path
        Target file path.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    logger.info(f"Dataset saved to {path}")


def load_dataset(uploaded_file: Optional[object] = None) -> pd.DataFrame:
    """
    Load the customer churn dataset using a multi-tier fallback strategy.

    The order of attempts is:
    1. Local file in /data/ directory
    2. Uploaded file via Streamlit uploader
    3. GitHub primary URL
    4. GitHub mirror URL
    5. Kaggle API
    6. Synthesized sample dataset (final fallback for demo purposes)

    Parameters
    ----------
    uploaded_file : Optional[object]
        A Streamlit UploadedFile object, if the user uploaded a file.

    Returns
    -------
    pd.DataFrame
        Loaded and validated customer churn dataset.

    Raises
    ------
    FileNotFoundError
        If all download strategies fail and no local data is available.
    """
    # 1. Try local data file
    if DATASET_PATH.exists():
        try:
            logger.info(f"Loading dataset from local path: {DATASET_PATH}")
            df = pd.read_csv(DATASET_PATH)
            valid, message = _validate_dataset(df)
            if valid:
                return _clean_dataset(df)
            logger.warning(f"Local dataset failed validation: {message}")
        except Exception as exc:
            logger.warning(f"Failed to read local dataset: {exc}")

    # 2. Try uploaded file
    if uploaded_file is not None:
        try:
            logger.info("Loading dataset from uploaded file")
            df = pd.read_csv(uploaded_file)
            valid, message = _validate_dataset(df)
            if valid:
                df = _clean_dataset(df)
                _save_dataset(df, DATASET_PATH)
                return df
            logger.warning(f"Uploaded dataset failed validation: {message}")
        except Exception as exc:
            logger.warning(f"Failed to read uploaded file: {exc}")

    # 3. Try GitHub primary URL
    df = _download_from_github(GITHUB_DATASET_URL)
    if df is not None:
        valid, message = _validate_dataset(df)
        if valid:
            df = _clean_dataset(df)
            _save_dataset(df, DATASET_PATH)
            return df
        logger.warning(f"GitHub primary dataset failed validation: {message}")

    # 4. Try GitHub mirror URL
    df = _download_from_github(GITHUB_DATASET_MIRROR)
    if df is not None:
        valid, message = _validate_dataset(df)
        if valid:
            df = _clean_dataset(df)
            _save_dataset(df, DATASET_PATH)
            return df
        logger.warning(f"GitHub mirror dataset failed validation: {message}")

    # 5. Try Kaggle
    df = _download_from_kaggle()
    if df is not None:
        valid, message = _validate_dataset(df)
        if valid:
            df = _clean_dataset(df)
            _save_dataset(df, DATASET_PATH)
            return df
        logger.warning(f"Kaggle dataset failed validation: {message}")

    # 6. Fall back to a synthetic sample dataset for demo / offline use
    logger.warning("All remote sources failed. Generating synthetic sample dataset.")
    df = _generate_synthetic_dataset()
    valid, message = _validate_dataset(df)
    if valid:
        df = _clean_dataset(df)
        _save_dataset(df, DATASET_PATH)
        return df

    raise FileNotFoundError(
        "Unable to load the churn dataset from any source. Please upload the "
        "Telco Customer Churn CSV manually via the application sidebar."
    )


def _generate_synthetic_dataset(n_samples: int = 7043) -> pd.DataFrame:
    """
    Generate a synthetic customer churn dataset for offline / demo use.

    The distribution roughly mirrors the well-known Telco Customer Churn dataset
    so that downstream models and analytics can run end-to-end without network access.

    Parameters
    ----------
    n_samples : int, default=7043
        Number of customers to generate.

    Returns
    -------
    pd.DataFrame
        Synthetic dataset with the same schema as the original Telco data.
    """
    import numpy as np

    np.random.seed(42)

    customer_ids = [f"SYN-{i:05d}" for i in range(n_samples)]
    gender = np.random.choice(["Male", "Female"], n_samples)
    senior_citizen = np.random.choice([0, 1], n_samples, p=[0.84, 0.16])
    partner = np.random.choice(["Yes", "No"], n_samples, p=[0.48, 0.52])
    dependents = np.random.choice(["Yes", "No"], n_samples, p=[0.30, 0.70])
    tenure = np.random.randint(0, 73, n_samples)
    phone_service = np.random.choice(["Yes", "No"], n_samples, p=[0.90, 0.10])
    internet_service = np.random.choice(
        ["DSL", "Fiber optic", "No"], n_samples, p=[0.34, 0.44, 0.22]
    )
    contract = np.random.choice(
        ["Month-to-month", "One year", "Two year"],
        n_samples,
        p=[0.55, 0.24, 0.21],
    )
    payment_method = np.random.choice(
        [
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)",
        ],
        n_samples,
        p=[0.34, 0.19, 0.22, 0.25],
    )
    monthly_charges = np.round(np.random.uniform(18.0, 118.0, n_samples), 2)
    total_charges = np.round(monthly_charges * tenure + np.random.normal(0, 50, n_samples), 2)
    total_charges = np.where(total_charges < 0, 0, total_charges)

    # Simulate churn probability correlated with realistic signals
    churn_logit = (
        -1.5
        + 1.4 * (contract == "Month-to-month")
        - 0.6 * (contract == "Two year")
        + 0.9 * (internet_service == "Fiber optic")
        + 0.7 * (payment_method == "Electronic check")
        - 0.02 * tenure
        + 0.005 * monthly_charges
        - 0.3 * (partner == "Yes")
        - 0.4 * (dependents == "Yes")
        + 0.4 * (senior_citizen == 1)
    )
    churn_prob = 1 / (1 + np.exp(-churn_logit))
    churn = np.where(np.random.rand(n_samples) < churn_prob, "Yes", "No")

    df = pd.DataFrame(
        {
            "customerID": customer_ids,
            "gender": gender,
            "SeniorCitizen": senior_citizen,
            "Partner": partner,
            "Dependents": dependents,
            "tenure": tenure,
            "PhoneService": phone_service,
            "InternetService": internet_service,
            "Contract": contract,
            "PaymentMethod": payment_method,
            "MonthlyCharges": monthly_charges,
            "TotalCharges": total_charges,
            "Churn": churn,
        }
    )
    return df


def get_dataset_info(df: pd.DataFrame) -> dict:
    """
    Compute basic dataset statistics for the dashboard overview.

    Parameters
    ----------
    df : pd.DataFrame
        Input dataset.

    Returns
    -------
    dict
        Dictionary with shape, churn rate, and basic descriptive statistics.
    """
    churn_rate = float((df["Churn"] == "Yes").mean() * 100) if "Churn" in df.columns else 0.0
    return {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "churn_rate_pct": round(churn_rate, 2),
        "non_churn_count": int((df["Churn"] == "No").sum()) if "Churn" in df.columns else 0,
        "churn_count": int((df["Churn"] == "Yes").sum()) if "Churn" in df.columns else 0,
        "avg_tenure": round(float(df["tenure"].mean()), 2) if "tenure" in df.columns else 0.0,
        "avg_monthly_charges": (
            round(float(df["MonthlyCharges"].mean()), 2) if "MonthlyCharges" in df.columns else 0.0
        ),
    }
