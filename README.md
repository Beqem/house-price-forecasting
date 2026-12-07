# Tbilisi Residential Real Estate Price Prediction

An end-to-end, leak-free tabular machine learning pipeline built to predict residential apartment prices (in GEL) across Tbilisi, Georgia. 

Originally developed for the ISET Data Science / Kaggle real estate forecasting challenge, this repository refactors experimental notebook workflows into modular, reproducible Python scripts with strict out-of-fold validation.

---

## Problem Statement & Data Challenges

Predicting apartment prices in Tbilisi requires handling substantial noise inherent to user-generated real estate listings:
* **Duplicate Listings:** Identical apartments are frequently re-posted by multiple agents or updated over time with slightly different descriptions.
* **Currency & Entry Errors:** Sellers occasionally input USD prices into GEL fields, enter placeholder figures (`1 GEL`, `999,999,999 GEL`), or record impossible physical attributes (e.g., `0 m²` area, invalid floor numbers).
* **High Spatial Variance:** Price per square meter shifts sharply across districts (*raions*) and proximity to transit and urban amenities.

---

## Repository Structure

```text
├── data/                   # Raw and processed datasets (gitignored)
├── notebooks/              # Exploratory data analysis (EDA) & error diagnostics
├── src/
│   ├── cleaning.py         # Deduplication, price anomaly filtering, physical sanity checks
│   ├── features.py         # Tag synonym merging, chronological proxy, POI spatial features
│   ├── models.py           # Ridge, HistGradientBoosting, Random Forest & comps blending
│   └── train.py            # StratifiedGroupKFold cross-validation & OOF evaluation
├── requirements.txt
└── README.md
