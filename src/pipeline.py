"""Main orchestration pipeline for airline anomaly detection."""

from pathlib import Path

import pandas as pd

from src.etl import load_data, clean_data, save_data
from src.features import compute_z_scores, build_feature_matrix, flag_statistical_outliers
from src.models import run_dbscan, classify_anomalies, train_interpretability_model


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"


def run_pipeline() -> dict:
    """Execute the full anomaly detection pipeline.

    Steps:
    1. Generate and clean synthetic data.
    2. Compute z-scores and build feature matrix.
    3. Run DBSCAN clustering.
    4. Classify anomalies.
    5. Train interpretability model.
    6. Save results.
    7. Print summary.

    Returns
    -------
    dict
        Dictionary with key artifacts (data, features, classifications, model).
    """
    # 1. Data generation and cleaning
    print("[1/7] Generating synthetic airline data...")
    airline_data, benchmarks = load_data()
    airline_data = clean_data(airline_data)

    # 2. Feature engineering
    print("[2/7] Computing z-scores...")
    z_scored = compute_z_scores(airline_data, benchmarks)
    z_scored = flag_statistical_outliers(z_scored, threshold=2.0)

    print("[3/7] Building feature matrix...")
    feature_matrix = build_feature_matrix(z_scored)

    # 3. DBSCAN clustering
    print("[4/7] Running DBSCAN clustering...")
    clustered = run_dbscan(feature_matrix, eps=1.2, min_samples=2)

    # 4. Anomaly classification
    print("[5/7] Classifying anomalies...")
    classifications = classify_anomalies(z_scored, clustered)

    # 5. Interpretability model
    print("[6/7] Training interpretability model (XGBoost + SHAP)...")
    # Encode labels as consecutive integers regardless of which types appear
    unique_types = sorted(classifications["anomaly_type"].unique())
    label_map = {t: i for i, t in enumerate(unique_types)}
    labels = classifications["anomaly_type"].map(label_map)

    # Merge classification labels into feature matrix for training
    train_features = feature_matrix.merge(
        classifications[["airline_code", "anomaly_type"]],
        on="airline_code",
        how="left",
    )
    numeric_features = train_features.select_dtypes(include=["number"])
    # Remove cluster column if present
    numeric_features = numeric_features.drop(columns=["cluster"], errors="ignore")

    model, shap_values, feature_names = train_interpretability_model(
        numeric_features, labels,
    )

    # 6. Save results
    print("[7/7] Saving results to data/...")
    save_data(airline_data, str(DATA_DIR / "airline_data.csv"))
    save_data(z_scored, str(DATA_DIR / "z_scored_data.csv"))
    save_data(clustered, str(DATA_DIR / "clustered_features.csv"))
    save_data(classifications, str(DATA_DIR / "classifications.csv"))

    # 7. Summary
    _print_summary(airline_data, classifications)

    return {
        "airline_data": airline_data,
        "z_scored": z_scored,
        "feature_matrix": feature_matrix,
        "clustered": clustered,
        "classifications": classifications,
        "model": model,
        "shap_values": shap_values,
        "feature_names": feature_names,
    }


def _print_summary(
    airline_data: pd.DataFrame,
    classifications: pd.DataFrame,
) -> None:
    """Print a human-readable pipeline summary."""
    n_airlines = airline_data["airline_code"].nunique()
    n_months = airline_data["month"].nunique()
    print("\n" + "=" * 60)
    print("AIRLINE PERFORMANCE ANOMALY DETECTION - SUMMARY")
    print("=" * 60)
    print(f"Airlines analyzed : {n_airlines}")
    print(f"Months covered    : {n_months}")
    print(f"Total records     : {len(airline_data)}")
    print()

    for atype in ["systemic", "situational", "normal"]:
        subset = classifications[classifications["anomaly_type"] == atype]
        codes = ", ".join(subset["airline_code"].tolist()) if len(subset) > 0 else "none"
        print(f"  {atype.upper():12s} ({len(subset)}): {codes}")

    print("=" * 60)


if __name__ == "__main__":
    run_pipeline()
