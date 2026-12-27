# Tbilisi Apartment Price Prediction

Predicting asking prices (GEL) of apartments in Tbilisi from real estate listings, built for a Kaggle / ISET Data Science challenge.

## Results

**Out-of-fold MAE: 52,771 GEL** (5-fold cross-validation), against a median asking price of about 229,000 GEL.

The blend weights were chosen on the same folds, so this estimate may be slightly optimistic.

## Data

4,761 training and 2,041 test listings. The main problems were:

- Missing values: about half of listings have no ceiling height, and 11% no district
- Impossible values, such as zero or six-figure floor areas
- Repeated listings of the same flat

## Approach

- **Cleaning:** invalid values are treated as missing, duplicates are merged and clear price errors removed from training data.
- **Features:** size, floor, amenities, district, distance to the city centre and nearby places, and a proxy for listing date.
- **Models:** a blend of Ridge regression, gradient boosting and random forest, combined with prices of matching flats where available.
- **Validation:** stratified group K-fold keeps exact duplicates in the same fold, and cleaning rules are fitted on training folds only.

## Next improvements

- Choose blend weights with nested cross-validation
- Reduce the gap between training and validation error
- Group near-identical listings in the same fold

## How to run

The notebook `main1.ipynb` is written for Kaggle:

1. Create a Kaggle notebook and upload `main1.ipynb`.
2. Attach the `tbilisi-apartment-price-challenge` competition data.
3. Attach the places dataset (`places-csv`).
4. Select **Save & Run All**.

Data files are not included in this repository.

## Tools

Python, pandas, NumPy, scikit-learn, Matplotlib
