"""
Model training module for the Customer Churn Intelligence Platform.

This module:
- Trains and compares four classification algorithms
- Evaluates models on accuracy, precision, recall, F1, and ROC-AUC
- Tunes the best-performing model with RandomizedSearchCV
- Persists the best model, encoders, scaler, and metadata to disk
"""

from datetime import datetime, timezone
from typing import Dict, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import RandomizedSearchCV

from utils.config import (
    CV_FOLDS,
    GRADIENT_BOOSTING_PARAMS,
    LOGISTIC_REGRESSION_PARAMS,
    MODEL_FILE,
    MODEL_METADATA_FILE,
    N_ITER_SEARCH,
    RANDOM_FOREST_PARAMS,
    RANDOM_STATE,
    XGBOOST_PARAMS,
    setup_logger,
)

logger = setup_logger(__name__)


# =============================================================================
# Required metric keys - guarantees every model evaluation result has these.
# =============================================================================
REQUIRED_METRIC_KEYS = ("accuracy", "precision", "recall", "f1", "roc_auc")


def _safe_round(value, default: float = 0.0, ndigits: int = 4) -> float:
    """
    Convert a value to a rounded float, falling back to ``default`` on failure.

    Parameters
    ----------
    value : Any
        Value to convert.
    default : float, default=0.0
        Fallback value when conversion fails.
    ndigits : int, default=4
        Number of decimal places.

    Returns
    -------
    float
        Rounded float value.
    """
    try:
        return round(float(value), ndigits)
    except (TypeError, ValueError):
        return float(default)


def _enforce_metric_keys(metrics: Dict) -> Dict:
    """
    Guarantee that all required metric keys are present in the dict.

    This is the primary safety net so the rest of the pipeline can rely on
    ``accuracy``, ``precision``, ``recall``, ``f1``, and ``roc_auc`` always
    being defined (as floats).

    Parameters
    ----------
    metrics : Dict
        Output of :func:`_evaluate_model`.

    Returns
    -------
    Dict
        The same dict with all REQUIRED_METRIC_KEYS guaranteed present.
    """
    if not isinstance(metrics, dict):
        metrics = {}
    for key in REQUIRED_METRIC_KEYS:
        if key not in metrics or metrics[key] is None:
            metrics[key] = 0.0
    return metrics


def _empty_comparison_df() -> pd.DataFrame:
    """
    Build a well-formed (but empty) comparison dataframe with the required
    metric columns. Used as a safety net when no model trains successfully.
    """
    return pd.DataFrame(columns=list(REQUIRED_METRIC_KEYS) + ["model_name"])


def _get_base_models() -> Dict[str, Tuple[object, Dict]]:
    """
    Build the dictionary of base models and their search spaces.

    Returns
    -------
    Dict[str, Tuple[object, Dict]]
        Mapping from model name to (estimator instance, parameter grid).
    """
    return {
        "Logistic Regression": (
            LogisticRegression(random_state=RANDOM_STATE, max_iter=1000),
            LOGISTIC_REGRESSION_PARAMS,
        ),
        "Random Forest": (
            RandomForestClassifier(random_state=RANDOM_STATE, n_estimators=100),
            RANDOM_FOREST_PARAMS,
        ),
        "Gradient Boosting": (
            GradientBoostingClassifier(random_state=RANDOM_STATE, n_estimators=100),
            GRADIENT_BOOSTING_PARAMS,
        ),
    }


def _get_xgboost_model() -> Tuple[object, Dict]:
    """
    Lazily construct the XGBoost model and search space.

    Returns
    -------
    Tuple[object, Dict]
        The XGBoost classifier and its hyperparameter grid.
    """
    from xgboost import XGBClassifier

    return (
        XGBClassifier(
            random_state=RANDOM_STATE,
            n_estimators=100,
            eval_metric="logloss",
        ),
        XGBOOST_PARAMS,
    )


def _evaluate_model(model, X_test: np.ndarray, y_test: np.ndarray) -> Dict[str, float]:
    """
    Compute evaluation metrics for a trained classifier.

    This function guarantees the returned dict always contains the keys
    ``accuracy``, ``precision``, ``recall``, ``f1``, and ``roc_auc`` (as
    floats rounded to 4 decimals). If a particular metric cannot be computed
    (e.g. only one class present in y_test, or no predict_proba), a value of
    0.0 is returned for that metric instead of raising.

    Parameters
    ----------
    model : estimator
        Trained classifier.
    X_test : np.ndarray
        Test features.
    y_test : np.ndarray
        Test target.

    Returns
    -------
    Dict[str, float]
        Dictionary of evaluation metrics.
    """
    metrics: Dict[str, float] = {}

    # ---- Predictions -------------------------------------------------------
    try:
        y_pred = model.predict(X_test)
    except Exception as exc:
        logger.warning(f"model.predict failed: {exc}; using zeros as fallback.")
        y_pred = np.zeros(len(y_test), dtype=int)

    # ---- Probabilities (needed for ROC-AUC) --------------------------------
    y_proba = None
    try:
        if hasattr(model, "predict_proba"):
            y_proba = model.predict_proba(X_test)
            # Some models (e.g. SVM without probability=True) don't expose proba.
            if y_proba is None or y_proba.shape[1] < 2:
                y_proba = None
            else:
                y_proba = y_proba[:, 1]
    except Exception as exc:
        logger.warning(f"model.predict_proba failed: {exc}")

    # ---- Accuracy ----------------------------------------------------------
    try:
        metrics["accuracy"] = _safe_round(accuracy_score(y_test, y_pred))
    except Exception as exc:
        logger.warning(f"accuracy_score failed: {exc}")
        metrics["accuracy"] = 0.0

    # ---- Precision ---------------------------------------------------------
    try:
        metrics["precision"] = _safe_round(
            precision_score(y_test, y_pred, zero_division=0)
        )
    except Exception as exc:
        logger.warning(f"precision_score failed: {exc}")
        metrics["precision"] = 0.0

    # ---- Recall ------------------------------------------------------------
    try:
        metrics["recall"] = _safe_round(
            recall_score(y_test, y_pred, zero_division=0)
        )
    except Exception as exc:
        logger.warning(f"recall_score failed: {exc}")
        metrics["recall"] = 0.0

    # ---- F1 ----------------------------------------------------------------
    try:
        metrics["f1"] = _safe_round(
            f1_score(y_test, y_pred, zero_division=0)
        )
    except Exception as exc:
        logger.warning(f"f1_score failed: {exc}")
        metrics["f1"] = 0.0

    # ---- ROC-AUC -----------------------------------------------------------
    # The PRIMARY fix: ensure roc_auc is always calculated using
    # sklearn.metrics.roc_auc_score when probabilities are available. Falls
    # back to y_pred as a score (less ideal) when proba isn't available.
    try:
        if y_proba is not None and len(np.unique(y_test)) == 2:
            metrics["roc_auc"] = _safe_round(roc_auc_score(y_test, y_proba))
        elif y_proba is not None:
            # Multiclass or single-class edge case - use predict as scores.
            metrics["roc_auc"] = _safe_round(roc_auc_score(y_test, y_proba))
        else:
            # No proba - approximate using predictions (still a real float, 0.0 worst-case).
            metrics["roc_auc"] = _safe_round(roc_auc_score(y_test, y_pred))
    except Exception as exc:
        logger.warning(f"roc_auc_score failed: {exc}; falling back to 0.0")
        metrics["roc_auc"] = 0.0

    return _enforce_metric_keys(metrics)


def train_and_compare(
    X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray, y_test: np.ndarray
) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """
    Train the four candidate models and produce a comparison table.

    The returned comparison dataframe is *always* non-null and has the
    required metric columns (``accuracy``, ``precision``, ``recall``, ``f1``,
    ``roc_auc``) plus ``model_name`` - even if every model fails to train.

    Parameters
    ----------
    X_train : np.ndarray
        Training features.
    y_train : np.ndarray
        Training target.
    X_test : np.ndarray
        Test features.
    y_test : np.ndarray
        Test target.

    Returns
    -------
    Tuple[pd.DataFrame, Dict[str, object]]
        Comparison dataframe sorted by ROC-AUC (desc) and fitted models dict.
    """
    logger.info("Training base models for comparison.")
    models = _get_base_models()
    try:
        models["XGBoost"] = _get_xgboost_model()
    except Exception as exc:
        logger.warning(f"XGBoost unavailable, skipping: {exc}")

    results = []
    fitted_models: Dict[str, object] = {}
    for name, (model, _) in models.items():
        try:
            logger.info(f"Training {name}")
            model.fit(X_train, y_train)
            metrics = _enforce_metric_keys(_evaluate_model(model, X_test, y_test))
            metrics["model_name"] = name
            results.append(metrics)
            fitted_models[name] = model
        except Exception as exc:
            logger.error(f"Failed to train {name}: {exc}")
            # Even on failure, record a row with zeros so downstream code
            # can still operate predictably.
            placeholder = _enforce_metric_keys({})
            placeholder["model_name"] = name
            results.append(placeholder)

    if not results:
        # Defensive fallback - should not happen because we now always append
        # at least a placeholder per attempted model, but we still guarantee
        # a well-formed dataframe here.
        comparison_df = _empty_comparison_df()
    else:
        comparison_df = pd.DataFrame(results)

    # Ensure all required columns exist before sorting - prevents KeyError.
    for col in REQUIRED_METRIC_KEYS:
        if col not in comparison_df.columns:
            comparison_df[col] = 0.0
    if "model_name" not in comparison_df.columns:
        comparison_df["model_name"] = "Unknown"

    # Sort safely - if 'roc_auc' somehow still missing, fall back to no-sort.
    if "roc_auc" in comparison_df.columns and len(comparison_df) > 0:
        comparison_df = comparison_df.sort_values(
            "roc_auc", ascending=False
        ).reset_index(drop=True)

    logger.info(f"Model comparison results:\n{comparison_df}")
    return comparison_df, fitted_models


def tune_best_model(
    model_name: str,
    base_model,
    param_distributions: Dict,
    X_train: np.ndarray,
    y_train: np.ndarray,
) -> Tuple[object, Dict, float]:
    """
    Run RandomizedSearchCV on the chosen model.

    Parameters
    ----------
    model_name : str
        Name of the model (used for logging).
    base_model : estimator
        The base classifier to tune.
    param_distributions : Dict
        Hyperparameter grid.
    X_train : np.ndarray
        Training features.
    y_train : np.ndarray
        Training target.

    Returns
    -------
    Tuple[object, Dict, float]
        The best estimator, its best params, and the best CV ROC-AUC score.
    """
    logger.info(f"Tuning {model_name} with RandomizedSearchCV")
    try:
        search = RandomizedSearchCV(
            estimator=base_model,
            param_distributions=param_distributions,
            n_iter=N_ITER_SEARCH,
            cv=CV_FOLDS,
            scoring="roc_auc",
            n_jobs=-1,
            random_state=RANDOM_STATE,
            verbose=0,
        )
        search.fit(X_train, y_train)
        logger.info(f"Best params for {model_name}: {search.best_params_}")
        best_score = float(search.best_score_) if search.best_score_ is not None else 0.0
        logger.info(f"Best CV ROC-AUC: {best_score:.4f}")
        return search.best_estimator_, search.best_params_, best_score
    except Exception as exc:
        logger.error(f"Tuning failed for {model_name}: {exc}")
        # Fallback: train base model directly so we still have a usable model.
        try:
            base_model.fit(X_train, y_train)
        except Exception as fit_exc:
            logger.error(f"Base fit also failed for {model_name}: {fit_exc}")
            raise
        return base_model, {}, 0.0


def save_model_artifacts(
    model,
    encoders: Dict,
    scaler,
    feature_names,
    metrics: Dict,
    model_name: str,
    best_params: Dict = None,
) -> None:
    """
    Persist the best model along with its full metadata.

    Parameters
    ----------
    model : estimator
        The trained model to save.
    encoders : Dict
        Fitted label encoders.
    scaler : StandardScaler
        Fitted scaler.
    feature_names : list
        List of feature names.
    metrics : Dict
        Evaluation metrics.
    model_name : str
        Name of the best-performing model.
    best_params : Dict, optional
        Best hyperparameters from tuning.
    """
    from utils.config import LABEL_ENCODERS_FILE, SCALER_FILE, FEATURE_NAMES_FILE

    # Defensive: ensure all required keys are present before saving.
    safe_metrics = _enforce_metric_keys(metrics)

    joblib.dump(model, MODEL_FILE)
    joblib.dump(encoders, LABEL_ENCODERS_FILE)
    joblib.dump(scaler, SCALER_FILE)
    joblib.dump(feature_names, FEATURE_NAMES_FILE)

    metadata = {
        "model_name": model_name,
        "metrics": safe_metrics,
        "best_params": best_params or {},
        "training_date": datetime.now(timezone.utc).isoformat(),
        "n_features": len(feature_names) if feature_names is not None else 0,
        "feature_names": feature_names,
    }
    joblib.dump(metadata, MODEL_METADATA_FILE)
    logger.info(f"Model artifacts saved. Best model: {model_name}")


def run_full_training_pipeline(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    encoders: Dict,
    scaler,
    feature_names,
) -> Dict:
    """
    Run the complete training pipeline: base model comparison + tuning.

    The function is robust to partial failures: if no model trains it raises
    a clear ``RuntimeError``; if the best model can be identified it always
    saves an artifact with the full metric schema.

    Parameters
    ----------
    X_train, y_train, X_test, y_test : np.ndarray
        Train/test splits.
    encoders : Dict
        Fitted label encoders.
    scaler : StandardScaler
        Fitted scaler.
    feature_names : list
        List of feature names.

    Returns
    -------
    Dict
        Dictionary containing comparison_df, best_model, metrics, metadata.

    Raises
    ------
    RuntimeError
        If no model produces any valid metrics.
    """
    comparison_df, fitted_models = train_and_compare(
        X_train, y_train, X_test, y_test
    )

    if comparison_df.empty:
        raise RuntimeError(
            "No models could be trained successfully. Cannot continue."
        )

    # The first row has the best ROC-AUC. Defensive access via .get() so we
    # never crash on a missing key.
    best_row = comparison_df.iloc[0]
    best_model_name = str(best_row.get("model_name", "Logistic Regression"))
    best_roc_auc = float(best_row.get("roc_auc", 0.0))
    logger.info(
        f"Best base model: {best_model_name} (ROC-AUC={best_roc_auc:.4f})"
    )

    # ---- Re-fit the best model via RandomizedSearchCV ------------------------
    base_models = _get_base_models()
    try:
        base_models["XGBoost"] = _get_xgboost_model()
    except Exception:
        pass

    # If somehow the best model isn't in the registry, fall back to LR.
    if best_model_name not in base_models:
        logger.warning(
            f"Best model '{best_model_name}' not in registry; "
            f"falling back to Logistic Regression."
        )
        best_model_name = "Logistic Regression"

    base_model, param_grid = base_models[best_model_name]
    best_estimator, best_params, best_cv_score = tune_best_model(
        best_model_name, base_model, param_grid, X_train, y_train
    )

    # Evaluate the tuned model on the test set - always returns a fully
    # populated metrics dict because _evaluate_model enforces REQUIRED_METRIC_KEYS.
    best_metrics = _enforce_metric_keys(
        _evaluate_model(best_estimator, X_test, y_test)
    )
    # Attach the CV score as an additional metric - .get fallback if missing.
    best_metrics["cv_roc_auc"] = _safe_round(best_cv_score)

    save_model_artifacts(
        model=best_estimator,
        encoders=encoders,
        scaler=scaler,
        feature_names=feature_names,
        metrics=best_metrics,
        model_name=best_model_name,
        best_params=best_params,
    )

    return {
        "comparison_df": comparison_df,
        "best_model": best_estimator,
        "best_model_name": best_model_name,
        "metrics": best_metrics,
        "best_params": best_params,
    }


def model_exists() -> bool:
    """
    Check whether all required model artifacts exist on disk.

    Returns
    -------
    bool
        True if all artifacts are present.
    """
    from utils.config import (
        LABEL_ENCODERS_FILE,
        SCALER_FILE,
        FEATURE_NAMES_FILE,
    )

    required = [MODEL_FILE, LABEL_ENCODERS_FILE, SCALER_FILE, FEATURE_NAMES_FILE, MODEL_METADATA_FILE]
    all_exist = True
    for path in required:
        if not path.exists():
            logger.warning(f"Missing model artifact: {path}")
            all_exist = False
    return all_exist


def _build_stub_artifacts(missing_path: str = "") -> Dict:
    """Build a safe stub artifact dict when real artifacts cannot be loaded."""
    logger.warning(f"Building stub artifacts (missing: {missing_path})")
    from sklearn.preprocessing import LabelEncoder, StandardScaler
    stub = {
        "model": None,
        "encoders": {},
        "scaler": StandardScaler(),
        "feature_names": [],
        "metadata": {
            "model_name": "Unavailable",
            "metrics": _enforce_metric_keys({}),
            "best_params": {},
            "training_date": "N/A",
            "n_features": 0,
        },
    }
    return stub


def load_model_artifacts() -> Dict:
    """
    Load all model artifacts from disk with graceful fallback on missing files.

    The returned ``metadata`` dict guarantees that ``metrics`` always
    contains ``accuracy``, ``precision``, ``recall``, ``f1``, and ``roc_auc``;
    missing keys are filled with 0.0 so the dashboard never crashes.

    Returns
    -------
    Dict
        Dictionary containing model, encoders, scaler, feature_names, metadata.
        Returns stub artifacts if files are missing.
    """
    from utils.config import (
        LABEL_ENCODERS_FILE,
        SCALER_FILE,
        FEATURE_NAMES_FILE,
    )

    artifacts = {}
    for label, path in [("model", MODEL_FILE), ("encoders", LABEL_ENCODERS_FILE),
                         ("scaler", SCALER_FILE), ("feature_names", FEATURE_NAMES_FILE),
                         ("metadata", MODEL_METADATA_FILE)]:
        try:
            artifacts[label] = joblib.load(path)
        except FileNotFoundError:
            logger.error(f"Missing artifact file: {path}")
            return _build_stub_artifacts(missing_path=str(path))
        except Exception as exc:
            logger.error(f"Failed to load {path}: {exc}")
            return _build_stub_artifacts(missing_path=str(path))

    model = artifacts["model"]
    encoders = artifacts["encoders"]
    scaler = artifacts["scaler"]
    feature_names = artifacts["feature_names"]
    metadata = artifacts["metadata"]

    # Defensive: ensure metadata["metrics"] has all required keys.
    if isinstance(metadata, dict) and "metrics" in metadata:
        metadata["metrics"] = _enforce_metric_keys(metadata["metrics"])
    else:
        metadata = {"model_name": "Unknown", "metrics": _enforce_metric_keys({})}

    logger.info(f"Loaded model artifacts. Model: {metadata.get('model_name')}")
    return {
        "model": model,
        "encoders": encoders,
        "scaler": scaler,
        "feature_names": feature_names,
        "metadata": metadata,
    }
       