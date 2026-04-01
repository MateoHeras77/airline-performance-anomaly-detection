"""Feature engineering: z-scores, aggregation, and statistical outlier flagging."""

import pandas as pd


def compute_z_scores(
    data: pd.DataFrame,
    benchmarks: pd.DataFrame,
) -> pd.DataFrame:
    """Compute per-airline per-month z-scores relative to airport averages.

    Parameters
    ----------
    data : pd.DataFrame
        Airline-level monthly performance data.
    benchmarks : pd.DataFrame
        Monthly airport-wide mean and std for each metric.

    Returns
    -------
    pd.DataFrame
        Original data augmented with z-score columns.
    """
    df = data.merge(benchmarks, on="month", how="left")

    metrics = ["on_time_pct", "avg_delay_min", "cancellation_rate"]
    for m in metrics:
        mean_col = f"{m}_mean"
        std_col = f"{m}_std"
        z_col = f"{m}_zscore"
        # Avoid division by zero; default z = 0 when std is negligible
        df[z_col] = df.apply(
            lambda row, mc=m, mu=mean_col, sd=std_col: (
                (row[mc] - row[mu]) / row[sd] if row[sd] > 1e-9 else 0.0
            ),
            axis=1,
        )

    # Drop the merged benchmark columns to keep things tidy
    drop_cols = [c for c in df.columns if c.endswith("_mean") or c.endswith("_std")]
    df = df.drop(columns=drop_cols)

    return df


def build_feature_matrix(data: pd.DataFrame) -> pd.DataFrame:
    """Aggregate per-airline features suitable for clustering.

    Creates one row per airline with mean z-scores, metric standard
    deviations, route complexity, and fleet age.

    Parameters
    ----------
    data : pd.DataFrame
        Z-scored airline data (output of ``compute_z_scores``).

    Returns
    -------
    pd.DataFrame
        Feature matrix indexed by airline_code.
    """
    zscore_cols = [c for c in data.columns if c.endswith("_zscore")]
    metric_cols = ["on_time_pct", "avg_delay_min", "cancellation_rate"]

    agg_dict: dict = {}
    for zc in zscore_cols:
        agg_dict[f"mean_{zc}"] = (zc, "mean")
    for mc in metric_cols:
        agg_dict[f"std_{mc}"] = (mc, "std")
    agg_dict["route_complexity"] = ("route_complexity", "first")
    agg_dict["fleet_age_proxy"] = ("fleet_age_proxy", "first")

    features = data.groupby("airline_code").agg(**agg_dict).reset_index()
    return features


def flag_statistical_outliers(
    data: pd.DataFrame,
    threshold: float = 2.0,
) -> pd.DataFrame:
    """Flag airline-months where any z-score exceeds the threshold.

    Parameters
    ----------
    data : pd.DataFrame
        Z-scored airline data.
    threshold : float
        Absolute z-score threshold for outlier detection.

    Returns
    -------
    pd.DataFrame
        Data with an ``is_outlier`` boolean column.
    """
    df = data.copy()
    zscore_cols = [c for c in df.columns if c.endswith("_zscore")]

    df["is_outlier"] = df[zscore_cols].abs().max(axis=1) > threshold
    return df
