# Tbilisi Apartment Price Prediction

Predicting asking prices (GEL) of apartments in Tbilisi from real estate listings, built for a Kaggle / ISET Data Science challenge.

## Results

**Out-of-fold MAE: 51,909 GEL** (5-fold cross-validation), against a median asking price of about 229,000 GEL.

| Model | MAE (GEL) |
|---|---|
| Ridge regression | 58,012 |
| Gradient boosting | 52,719 |
| Boosting (90%) + random forest (10%) | 52,685 |
| With comparable flats | **51,909** |

Ridge is kept as a baseline; the chosen blend gives it zero weight. Blend weights were chosen on the same folds, so the final score may be slightly optimistic.

![Predicted vs actual prices](images/04_predicted_vs_actual.png)

![Error by price band](images/05_error_by_price_band.png)

![Learning curve](images/08_learning_curve_overfitting.png)

The learning curve covers the boosting model (one seed). It still overfits: the training-validation gap at full size is about 27,900 GEL, though it narrows as data is added.

## Data

4,761 training and 2,041 test listings, with missing values, impossible values and repeated listings. Nearby-place features had a negligible effect: MAE was 51,909 GEL with them and 51,933 GEL without. The place file is not included; `train.py` runs without it.

## Approach

- **Cleaning:** invalid values are treated as missing, duplicates are merged and clear price errors removed from training data.
- **Features:** size, floor, amenities, district, distances to the centre and nearby places, and a proxy for listing date.
- **Comparables:** where a matching flat exists (about 8% of validation rows), its price is blended into the prediction.
- **Validation:** stratified group K-fold keeps exact duplicates in the same fold, and cleaning rules are fitted on training folds only.

## Limitations

- Some place categories have very few entries (one university, one entertainment venue, two transport hubs).
- Near-identical listings can still fall in different folds.

## How to run

1. `pip install -r requirements.txt`
2. Put `train.json` and `test.json` in a `data/` folder.
3. Run `python train.py`. Results are saved in `outputs/`.

`tbilisi_price_model.ipynb` contains the exploration and diagnostics. Unlike `train.py`, it requires `places.csv`.

## Tools

Python, pandas, NumPy, scikit-learn, Matplotlib
