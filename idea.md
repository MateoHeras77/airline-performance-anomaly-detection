# Anomaly Detection in Airline Performance at YYZ

## Overview

Identify airlines with consistently poor on-time performance (OTP) at YYZ using statistical anomaly detection (Z-score) and density-based clustering (DBSCAN). The analysis distinguishes between systemic underperformers and airlines affected by temporary disruptions.

## Objective

Flag carriers whose performance deviates significantly from peers, supporting informed conversations with airline partners about operational improvements.

## Data

All data is **simulated**:

- **Airline performance records**: Synthetic monthly OTP metrics (on-time %, average delay, cancellation rate) for a set of simulated carriers operating at YYZ.
- **Operational context**: Generated variables for route complexity, fleet age proxy, and seasonal demand pressure per carrier.
- **Baseline benchmarks**: Simulated airport-wide averages and standard deviations by month.

## Approach

1. Generate a synthetic multi-carrier performance dataset with a mix of reliable and underperforming airlines.
2. Compute Z-scores for each carrier's OTP relative to monthly airport averages.
3. Apply DBSCAN on multi-dimensional performance features to find natural groupings and outliers.
4. Cross-reference statistical outliers with operational context to distinguish systemic vs situational issues.
5. Visualize carrier performance distributions, anomaly flags, and temporal trends.

## Impact

Provides airport authority with data-driven evidence for airline performance management and partnership discussions.
