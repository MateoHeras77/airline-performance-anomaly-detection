"""Extract, transform, load utilities for airline performance data."""

from pathlib import Path

import pandas as pd

from src.data_generation import generate_airline_data, generate_monthly_benchmarks


def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate synthetic data and return airline records with benchmarks."""
    airline_data = generate_airline_data()
    benchmarks = generate_monthly_benchmarks(airline_data)
    return airline_data, benchmarks


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Apply basic cleaning: enforce dtypes and clip extreme outliers.

    Parameters
    ----------
    df : pd.DataFrame
        Raw airline performance data.

    Returns
    -------
    pd.DataFrame
        Cleaned dataframe.
    """
    df = df.copy()

    # Ensure correct dtypes
    if "month" in df.columns:
        df["month"] = pd.to_datetime(df["month"])
    if "on_time_pct" in df.columns:
        df["on_time_pct"] = df["on_time_pct"].astype(float)
    if "avg_delay_min" in df.columns:
        df["avg_delay_min"] = df["avg_delay_min"].astype(float)
    if "cancellation_rate" in df.columns:
        df["cancellation_rate"] = df["cancellation_rate"].astype(float)

    # Clip outliers to physically plausible ranges
    if "on_time_pct" in df.columns:
        df["on_time_pct"] = df["on_time_pct"].clip(0.0, 100.0)
    if "avg_delay_min" in df.columns:
        df["avg_delay_min"] = df["avg_delay_min"].clip(0.0, 300.0)
    if "cancellation_rate" in df.columns:
        df["cancellation_rate"] = df["cancellation_rate"].clip(0.0, 1.0)

    # Drop rows with all-null metric values
    metric_cols = ["on_time_pct", "avg_delay_min", "cancellation_rate"]
    present = [c for c in metric_cols if c in df.columns]
    if present:
        df = df.dropna(subset=present, how="all")

    return df.reset_index(drop=True)


def save_data(df: pd.DataFrame, path: str) -> None:
    """Save a dataframe to CSV, creating parent directories if needed.

    Parameters
    ----------
    df : pd.DataFrame
        Data to persist.
    path : str
        Destination file path.
    """
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(dest, index=False)
