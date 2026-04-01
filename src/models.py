"""Anomaly detection models: DBSCAN clustering and XGBoost interpretability."""

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier
import shap


def run_dbscan(
    features: pd.DataFrame,
    eps: float = 1.2,
    min_samples: int = 2,
) -> pd.DataFrame:
    """Run DBSCAN on the airline feature matrix.

    Parameters
    ----------
    features : pd.DataFrame
        Per-airline feature matrix (output of ``build_feature_matrix``).
    eps : float
        DBSCAN neighbourhood radius.
    min_samples : int
        Minimum samples to form a dense region.

    Returns
    -------
    pd.DataFrame
        Features dataframe augmented with a ``cluster`` column.
        Cluster -1 indicates noise / outlier.
    """
    numeric_cols = features.select_dtypes(include=[np.number]).columns.tolist()
    scaler = StandardScaler()
    X = scaler.fit_transform(features[numeric_cols])

    db = DBSCAN(eps=eps, min_samples=min_samples)
    labels = db.fit_predict(X)

    result = features.copy()
    result["cluster"] = labels
    return result


def classify_anomalies(
    z_scored: pd.DataFrame,
    clusters: pd.DataFrame,
) -> pd.DataFrame:
    """Cross-reference z-score outliers with DBSCAN clusters.

    Classification rules:
    - **systemic**: airline is a DBSCAN outlier (cluster == -1) AND has
      a high proportion of z-score outlier months.
    - **situational**: airline is NOT a DBSCAN outlier but has some
      z-score outlier months (temporary disruptions).
    - **normal**: everything else.

    Parameters
    ----------
    z_scored : pd.DataFrame
        Airline data with ``is_outlier`` column.
    clusters : pd.DataFrame
        Output of ``run_dbscan`` with ``airline_code`` and ``cluster``.

    Returns
    -------
    pd.DataFrame
        Per-airline classification with columns ``airline_code``,
        ``anomaly_type``, ``outlier_month_ratio``, ``cluster``.
    """
    # Compute per-airline outlier ratio
    outlier_stats = (
        z_scored.groupby("airline_code")["is_outlier"]
        .mean()
        .reset_index()
        .rename(columns={"is_outlier": "outlier_month_ratio"})
    )

    merged = outlier_stats.merge(
        clusters[["airline_code", "cluster"]],
        on="airline_code",
        how="left",
    )

    conditions = [
        (merged["cluster"] == -1) & (merged["outlier_month_ratio"] >= 0.15),
        (merged["outlier_month_ratio"] > 0.05) & (merged["outlier_month_ratio"] < 0.15),
    ]
    choices = ["systemic", "situational"]
    merged["anomaly_type"] = np.select(conditions, choices, default="normal")

    return merged


def train_interpretability_model(
    features: pd.DataFrame,
    labels: pd.Series,
) -> tuple:
    """Train an XGBoost classifier for SHAP-based interpretation.

    Parameters
    ----------
    features : pd.DataFrame
        Numeric feature matrix (one row per airline).
    labels : pd.Series
        Encoded anomaly labels (e.g. 0=normal, 1=situational, 2=systemic).

    Returns
    -------
    tuple[XGBClassifier, np.ndarray, list[str]]
        Trained model, SHAP values array, and feature name list.
    """
    numeric_cols = features.select_dtypes(include=[np.number]).columns.tolist()
    X = features[numeric_cols].values
    feature_names = numeric_cols

    model = XGBClassifier(
        n_estimators=100,
        max_depth=3,
        learning_rate=0.1,
        eval_metric="mlogloss",
        random_state=42,
    )
    model.fit(X, labels)

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X)

    return model, shap_values, feature_names
