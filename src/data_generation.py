"""Synthetic airline on-time performance data generation for YYZ airport."""

import numpy as np
import pandas as pd


AIRLINE_CODES = [
    "AC", "WJ", "TS", "PD", "F8", "QK", "7F", "MO", "KV", "3K",
    "RV", "Y4", "NK", "G4", "XP",
]

AIRLINE_NAMES = [
    "Air Canada", "WestJet", "Air Transat", "Porter Airlines",
    "Flair Airlines", "Jazz Aviation", "First Air", "Morningstar Air",
    "KV Airlines", "Cathay Dragon", "Air Riviera", "Volaris",
    "Spirit Airlines", "Allegiant Air", "Xpress Airlines",
]

# Airlines that are systemic underperformers
ANOMALOUS_CODES = {"F8", "NK", "Y4"}

# Airline with a temporary disruption
TEMP_DISRUPTION_CODE = "MO"


def _seasonal_factor(month: int) -> float:
    """Return a seasonal disruption factor (higher = worse performance).

    Winter (Dec-Feb) and summer (Jun-Aug) see degraded performance.
    """
    if month in (12, 1, 2):
        return 1.25
    if month in (6, 7, 8):
        return 1.15
    if month in (3, 4, 5, 9, 10, 11):
        return 1.0
    return 1.0


def _seasonal_demand(month: int) -> float:
    """Return a seasonal demand multiplier."""
    if month in (6, 7, 8):
        return 1.35
    if month in (12, 1):
        return 1.20
    if month in (3, 4, 5):
        return 0.95
    return 1.0


def generate_airline_data(
    n_airlines: int = 15,
    n_months: int = 24,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate synthetic monthly airline performance data at YYZ.

    Parameters
    ----------
    n_airlines : int
        Number of airlines (max 15).
    n_months : int
        Number of months to simulate.
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    pd.DataFrame
        Dataframe with one row per airline per month.
    """
    rng = np.random.default_rng(seed)
    codes = AIRLINE_CODES[:n_airlines]
    names = AIRLINE_NAMES[:n_airlines]

    # Static per-airline attributes
    route_complexity = rng.integers(5, 51, size=n_airlines)
    fleet_age_proxy = rng.uniform(3.0, 25.0, size=n_airlines).round(1)

    # Base on-time percentage per airline
    base_otp = {}
    for code in codes:
        if code in ANOMALOUS_CODES:
            base_otp[code] = rng.uniform(48.0, 62.0)
        else:
            base_otp[code] = rng.uniform(80.0, 93.0)

    start_date = pd.Timestamp("2024-01-01")
    months = pd.date_range(start=start_date, periods=n_months, freq="MS")

    # Temporary disruption window for Morningstar Air (months 8-10, i.e. Aug-Oct 2024)
    disruption_start = 7  # index 7 = Aug 2024
    disruption_end = 10   # exclusive

    records: list[dict] = []
    for month_idx, month_ts in enumerate(months):
        m = month_ts.month
        s_factor = _seasonal_factor(m)
        s_demand = _seasonal_demand(m)

        for i, code in enumerate(codes):
            otp_base = base_otp[code]

            # Seasonal degradation
            seasonal_noise = (s_factor - 1.0) * rng.uniform(8.0, 15.0)
            otp = otp_base - seasonal_noise + rng.normal(0, 1.8)

            # Temporary disruption for Morningstar Air
            if code == TEMP_DISRUPTION_CODE and disruption_start <= month_idx < disruption_end:
                otp -= rng.uniform(18.0, 25.0)

            otp = np.clip(otp, 30.0, 99.5)

            # Average delay inversely correlated with OTP
            avg_delay = max(1.0, (100 - otp) * rng.uniform(0.55, 0.75) + rng.normal(0, 1.5))

            # Cancellation rate
            if code in ANOMALOUS_CODES:
                cancel_base = rng.uniform(0.05, 0.10)
            elif code == TEMP_DISRUPTION_CODE and disruption_start <= month_idx < disruption_end:
                cancel_base = rng.uniform(0.08, 0.14)
            else:
                cancel_base = rng.uniform(0.01, 0.045)
            cancellation_rate = np.clip(
                cancel_base + (s_factor - 1.0) * rng.uniform(0.005, 0.015) + rng.normal(0, 0.003),
                0.005,
                0.20,
            )

            records.append(
                {
                    "airline_code": code,
                    "airline_name": names[i],
                    "month": month_ts,
                    "on_time_pct": round(otp, 2),
                    "avg_delay_min": round(avg_delay, 2),
                    "cancellation_rate": round(cancellation_rate, 4),
                    "route_complexity": int(route_complexity[i]),
                    "fleet_age_proxy": float(fleet_age_proxy[i]),
                    "seasonal_demand": round(s_demand, 2),
                }
            )

    df = pd.DataFrame(records)
    df = df.sort_values(["month", "airline_code"]).reset_index(drop=True)
    return df


def generate_monthly_benchmarks(data: pd.DataFrame) -> pd.DataFrame:
    """Compute airport-wide monthly averages and standard deviations.

    Parameters
    ----------
    data : pd.DataFrame
        Output of ``generate_airline_data``.

    Returns
    -------
    pd.DataFrame
        One row per month with mean/std for key metrics.
    """
    metrics = ["on_time_pct", "avg_delay_min", "cancellation_rate"]
    agg_funcs = {}
    for m in metrics:
        agg_funcs[f"{m}_mean"] = (m, "mean")
        agg_funcs[f"{m}_std"] = (m, "std")

    benchmarks = data.groupby("month").agg(**agg_funcs).reset_index()
    return benchmarks
