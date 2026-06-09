"""
Customer segmentation module for the Customer Churn Intelligence Platform.

This module implements KMeans clustering to group customers into actionable
cohorts based on tenure, charges, contract, and predicted churn probability.
A PCA-based 2D visualization is also produced.
"""

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import plotly.express as px
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from utils.config import N_CLUSTERS, SEGMENT_LABELS, setup_logger

logger = setup_logger(__name__)


def _assign_segment_labels(stats: pd.DataFrame) -> Dict[int, str]:
    """
    Assign human-readable labels to clusters based on their statistics.

    Parameters
    ----------
    stats : pd.DataFrame
        Cluster-level statistics indexed by cluster id with columns including
        ``avg_tenure``, ``avg_monthly_charges``, and ``avg_churn_probability``.

    Returns
    -------
    Dict[int, str]
        Mapping from cluster id to segment name.
    """
    if stats.empty:
        return {}

    sorted_by_tenure = stats.sort_values("avg_tenure", ascending=False)
    sorted_by_charges = stats.sort_values("avg_monthly_charges", ascending=False)
    sorted_by_churn = stats.sort_values("avg_churn_probability", ascending=False)

    labels_map: Dict[int, str] = {}

    # Highest churn probability -> At-Risk
    if len(sorted_by_churn) > 0:
        labels_map[sorted_by_churn.index[0]] = "At-Risk Customers"

    # Highest monthly charges -> Premium
    for cluster_id in sorted_by_charges.index:
        if cluster_id not in labels_map:
            labels_map[cluster_id] = "Premium Customers"
            break

    # Lowest tenure -> New Customers
    for cluster_id in sorted_by_tenure.index[::-1]:
        if cluster_id not in labels_map:
            labels_map[cluster_id] = "New Customers"
            break

    # Remaining -> Loyal Customers
    for cluster_id in stats.index:
        if cluster_id not in labels_map:
            labels_map[cluster_id] = "Loyal Customers"

    return labels_map


def perform_segmentation(
    df: pd.DataFrame, probabilities: np.ndarray, n_clusters: int = N_CLUSTERS
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Run KMeans clustering and return labeled data, segment statistics, and
    PCA 2D coordinates.

    Parameters
    ----------
    df : pd.DataFrame
        Customer dataframe.
    probabilities : np.ndarray
        Predicted churn probabilities aligned with df.
    n_clusters : int, default=N_CLUSTERS
        Number of clusters to form.

    Returns
    -------
    Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]
        Tuple of (df_with_segments, segment_stats, pca_coordinates).
    """
    logger.info(f"Running KMeans with {n_clusters} clusters")
    work_df = df.copy().reset_index(drop=True)
    work_df["churn_probability"] = probabilities

    feature_columns = ["tenure", "MonthlyCharges", "TotalCharges", "churn_probability"]

    # Defensive: coerce all feature columns to numeric so that a raw_df with
    # string-typed TotalCharges (e.g. " " entries) does not crash StandardScaler.
    for col in feature_columns:
        if col in work_df.columns:
            work_df[col] = pd.to_numeric(work_df[col], errors="coerce")

    features = work_df[feature_columns].fillna(0).values

    scaler = StandardScaler()
    features_scaled = scaler.fit_transform(features)

    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    cluster_labels = kmeans.fit_predict(features_scaled)
    work_df["cluster"] = cluster_labels

    # Compute segment statistics
    stats = (
        work_df.groupby("cluster")
        .agg(
            size=("cluster", "size"),
            avg_tenure=("tenure", "mean"),
            avg_monthly_charges=("MonthlyCharges", "mean"),
            avg_total_charges=("TotalCharges", "mean"),
            avg_churn_probability=("churn_probability", "mean"),
            churn_rate=("Churn", lambda s: (s == "Yes").mean() * 100),
        )
        .round(2)
    )

    label_map = _assign_segment_labels(stats)
    work_df["segment"] = work_df["cluster"].map(label_map)
    stats["segment"] = stats.index.map(label_map)
    stats = stats.reset_index()

    # PCA 2D coordinates
    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(features_scaled)
    coords_df = pd.DataFrame(
        {
            "PC1": coords[:, 0],
            "PC2": coords[:, 1],
            "cluster": cluster_labels,
            "segment": work_df["segment"],
            "tenure": work_df["tenure"],
            "MonthlyCharges": work_df["MonthlyCharges"],
            "churn_probability": probabilities,
        }
    )

    return work_df, stats, coords_df


def plot_segments(coords_df: pd.DataFrame) -> "plotly.graph_objects.Figure":
    """
    Plot customer segments in PCA 2D space.

    Parameters
    ----------
    coords_df : pd.DataFrame
        Output of :func:`perform_segmentation`.

    Returns
    -------
    plotly.graph_objects.Figure
        Plotly scatter plot.
    """
    fig = px.scatter(
        coords_df,
        x="PC1",
        y="PC2",
        color="segment",
        hover_data=["tenure", "MonthlyCharges", "churn_probability"],
        title="Customer Segments (PCA 2D Projection)",
        color_discrete_sequence=px.colors.qualitative.Set2,
    )
    fig.update_layout(plot_bgcolor="white")
    return fig


def get_segment_kpis(stats: pd.DataFrame) -> List[Dict]:
    """
    Convert segment statistics into a list of KPI dictionaries for the dashboard.

    Parameters
    ----------
    stats : pd.DataFrame
        Segment statistics from :func:`perform_segmentation`.

    Returns
    -------
    List[Dict]
        List of segment KPI dicts.
    """
    kpis = []
    for _, row in stats.iterrows():
        kpis.append(
            {
                "segment": row["segment"],
                "size": int(row["size"]),
                "avg_tenure": float(row["avg_tenure"]),
                "avg_monthly_charges": float(row["avg_monthly_charges"]),
                "avg_churn_probability": float(row["avg_churn_probability"]),
                "churn_rate": float(row["churn_rate"]),
            }
        )
    return kpis
