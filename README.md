# Anomaly Detection in Airline Performance at YYZ

## Overview

This project applies anomaly detection techniques to airline on-time performance data at Toronto Pearson International Airport (YYZ). The goal is to identify unusual patterns in flight delays, cancellations, and operational metrics using statistical and machine learning methods.

The pipeline generates synthetic airline performance data, detects anomalies through Z-score analysis and DBSCAN clustering, and explains the key drivers of anomalous behavior using SHAP (SHapley Additive exPlanations) feature importance.

## Project Structure

```
airline-performance-anomaly-detection/
├── pyproject.toml          # Project metadata and dependencies
├── README.md               # This file
├── .gitignore              # Git ignore rules
├── data/                   # Generated synthetic datasets (CSV files)
│   └── .gitkeep
├── notebooks/              # Jupyter notebooks for exploration and analysis
│   └── .gitkeep
└── src/                    # Source code for the detection pipeline
    ├── __init__.py
    ├── data_generator.py   # Synthetic data generation
    ├── preprocessing.py    # Data cleaning and feature engineering
    ├── anomaly_detection.py# Z-score and DBSCAN anomaly detection
    ├── explainability.py   # SHAP-based feature importance analysis
    ├── visualization.py    # Plotly, Matplotlib, and Seaborn visualizations
    └── pipeline.py         # End-to-end orchestration
```

## Setup

This project uses [uv](https://docs.astral.sh/uv/) for dependency management.

```bash
# Clone the repository
git clone <repository-url>
cd airline-performance-anomaly-detection

# Install dependencies and create the virtual environment
uv sync
```

## Usage

### Run the Full Pipeline

```bash
uv run python -m src.pipeline
```

This will:
1. Generate synthetic airline performance data for YYZ.
2. Preprocess and engineer features from the raw data.
3. Run Z-score anomaly detection to flag statistically unusual observations.
4. Apply DBSCAN clustering to identify density-based anomaly groups.
5. Compute SHAP feature importance to explain why each anomaly was flagged.
6. Produce visualizations and save results to the `data/` directory.

### Explore Notebooks

```bash
uv run jupyter notebook notebooks/
```

Notebooks provide interactive exploration of the data, intermediate results, and visualizations.

## Methodology

### Z-Score Analysis

Each numeric feature (e.g., departure delay, arrival delay, taxi-out time) is standardized, and observations with absolute Z-scores exceeding a configurable threshold are flagged as anomalies. This captures univariate outliers -- individual metrics that deviate significantly from typical values.

### DBSCAN Clustering

Density-Based Spatial Clustering of Applications with Noise (DBSCAN) groups flights into clusters based on multi-dimensional feature similarity. Points that do not belong to any cluster (labeled as noise by DBSCAN) are treated as anomalies. This approach captures multivariate outliers that may not stand out on any single dimension but are unusual when considered jointly.

### Feature Importance with SHAP

An XGBoost classifier is trained to distinguish normal flights from detected anomalies. SHAP values are then computed to quantify each feature's contribution to the anomaly prediction. This provides interpretable explanations for why specific flights were flagged, enabling domain experts to validate and act on the results.

## Data

All data used in this project is **synthetic and simulated**. The data generator creates realistic airline performance records inspired by publicly available aviation statistics, including:

- Scheduled and actual departure/arrival times
- Delay durations (departure, arrival, taxi-out, taxi-in)
- Cancellation and diversion flags
- Carrier and flight identifiers
- Day-of-week and seasonal patterns

No real airline or passenger data is used at any point.

## Key Outputs and Visualizations

- **Anomaly summary table**: Flagged flights with anomaly scores and method labels (Z-score, DBSCAN, or both).
- **Delay distribution plots**: Histograms and box plots of delay metrics with anomalies highlighted.
- **DBSCAN cluster scatter plots**: 2D projections (via PCA) showing cluster assignments and noise points.
- **SHAP summary and waterfall plots**: Global feature importance rankings and per-instance explanations.
- **Time-series trend plots**: Daily/weekly anomaly counts overlaid on aggregate delay trends.

All interactive visualizations are generated with Plotly and can be viewed in notebooks or exported as static images via Kaleido. Static plots use Matplotlib and Seaborn.

## License

This project is for educational and research purposes.
