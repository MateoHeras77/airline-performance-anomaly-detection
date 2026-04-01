"""Plotly-based visualization helpers for airline anomaly analysis."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from sklearn.decomposition import PCA


def plot_otp_distribution(data: pd.DataFrame) -> go.Figure:
    """Box plot of on-time performance distribution by airline.

    Parameters
    ----------
    data : pd.DataFrame
        Airline performance data with ``airline_code`` and ``on_time_pct``.

    Returns
    -------
    go.Figure
    """
    fig = px.box(
        data,
        x="airline_code",
        y="on_time_pct",
        color="airline_code",
        title="On-Time Performance Distribution by Airline (YYZ)",
        labels={"on_time_pct": "On-Time %", "airline_code": "Airline"},
    )
    fig.update_layout(showlegend=False, xaxis_tickangle=-45)
    return fig


def plot_zscore_heatmap(data: pd.DataFrame) -> go.Figure:
    """Heatmap of on-time performance z-scores by airline and month.

    Parameters
    ----------
    data : pd.DataFrame
        Z-scored data with ``airline_code``, ``month``, and
        ``on_time_pct_zscore``.

    Returns
    -------
    go.Figure
    """
    pivot = data.pivot_table(
        index="airline_code",
        columns="month",
        values="on_time_pct_zscore",
        aggfunc="mean",
    )

    fig = go.Figure(
        data=go.Heatmap(
            z=pivot.values,
            x=[str(c)[:7] for c in pivot.columns],
            y=pivot.index.tolist(),
            colorscale="RdBu_r",
            zmid=0,
            colorbar_title="Z-Score",
        )
    )
    fig.update_layout(
        title="On-Time Performance Z-Scores (Airline x Month)",
        xaxis_title="Month",
        yaxis_title="Airline",
    )
    return fig


def plot_anomaly_scatter(features: pd.DataFrame) -> go.Figure:
    """2-D PCA scatter plot colored by cluster / anomaly type.

    Parameters
    ----------
    features : pd.DataFrame
        Feature matrix with numeric columns and ``cluster`` or
        ``anomaly_type`` for coloring.

    Returns
    -------
    go.Figure
    """
    numeric_cols = features.select_dtypes(include=[np.number]).columns.tolist()
    # Exclude cluster label from PCA input
    pca_cols = [c for c in numeric_cols if c != "cluster"]

    pca = PCA(n_components=2)
    components = pca.fit_transform(features[pca_cols].fillna(0))

    plot_df = pd.DataFrame(
        {"PC1": components[:, 0], "PC2": components[:, 1]},
    )
    plot_df["airline_code"] = features["airline_code"].values

    color_col = "anomaly_type" if "anomaly_type" in features.columns else "cluster"
    plot_df[color_col] = features[color_col].astype(str).values

    fig = px.scatter(
        plot_df,
        x="PC1",
        y="PC2",
        color=color_col,
        text="airline_code",
        title="Airline Clusters (PCA Projection)",
    )
    fig.update_traces(textposition="top center")
    fig.update_layout(
        xaxis_title=f"PC1 ({pca.explained_variance_ratio_[0]:.1%} var)",
        yaxis_title=f"PC2 ({pca.explained_variance_ratio_[1]:.1%} var)",
    )
    return fig


def plot_temporal_trends(
    data: pd.DataFrame,
    airline_codes: list[str],
) -> go.Figure:
    """Line chart of on-time performance over time for selected airlines.

    Parameters
    ----------
    data : pd.DataFrame
        Airline data with ``month``, ``airline_code``, ``on_time_pct``.
    airline_codes : list[str]
        Airline codes to include in the chart.

    Returns
    -------
    go.Figure
    """
    subset = data[data["airline_code"].isin(airline_codes)]
    fig = px.line(
        subset,
        x="month",
        y="on_time_pct",
        color="airline_code",
        markers=True,
        title="On-Time Performance Trends",
        labels={"on_time_pct": "On-Time %", "month": "Month"},
    )
    return fig


def plot_feature_importance(
    shap_values: np.ndarray,
    feature_names: list[str],
) -> go.Figure:
    """SHAP summary bar plot built with Plotly.

    If ``shap_values`` is 3-D (multi-class), the mean absolute value
    across all classes is used.

    Parameters
    ----------
    shap_values : np.ndarray
        SHAP values array from TreeExplainer.
    feature_names : list[str]
        Corresponding feature names.

    Returns
    -------
    go.Figure
    """
    sv = np.array(shap_values)
    if sv.ndim == 3:
        # Average absolute SHAP across classes
        importance = np.mean(np.abs(sv), axis=(0, 2)) if sv.shape[0] == len(feature_names) else np.mean(np.abs(sv), axis=0).mean(axis=0)
        # More robust: shape is (n_classes, n_samples, n_features)
        importance = np.mean([np.abs(sv[c]).mean(axis=0) for c in range(sv.shape[0])], axis=0)
    else:
        importance = np.abs(sv).mean(axis=0)

    order = np.argsort(importance)[::-1]
    sorted_names = [feature_names[i] for i in order]
    sorted_vals = importance[order]

    fig = go.Figure(
        go.Bar(x=sorted_vals, y=sorted_names, orientation="h")
    )
    fig.update_layout(
        title="Feature Importance (Mean |SHAP|)",
        xaxis_title="Mean |SHAP value|",
        yaxis=dict(autorange="reversed"),
    )
    return fig
