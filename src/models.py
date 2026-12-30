"""Ridge, boosting, random forest and comparable flats."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import features
from .cleaning import same_flat_key
from .config import BAG_SEEDS, CAT, FOREST_WEIGHT, MEASURES
from .features import interaction_cols

NUM_FOR_MODELS = ['log_area', 'total_square', 'area_per_room', 'rooms', 'bedrooms', 'toilet', 'floor_current',
                  'floor_total', 'floor_ratio', 'is_ground_floor', 'is_top_floor', 'ceiling_height', 'is_mansard',
                  'is_addaptived', 'listing_seq', 'dist_centre_km', 'lat', 'lon', 'balcony_area', 'balcony_count',
                  'veranda_area', 'loggia_area', 'has_balcony', 'has_veranda', 'has_loggia', 'district_imputed',
                  'status_imputed', 'area_flag', 'floor_flag']
MISSING_FLAGS = [f'{c}_missing' for c in MEASURES] + ['total_square_missing']

def model_numeric(X, R):
    return NUM_FOR_MODELS + features.PLACE_NUM + MISSING_FLAGS + [c for c in X.columns if c.startswith('tag_') and c != 'tag_ids']

def ridge_predict(Xtr, ytr, Xva, R):
    num = model_numeric(Xtr, R)
    inter = interaction_cols(R)
    cats = ['status', 'centre_zone', 'raion', 'dist']
    pre = ColumnTransformer([
        ('num', make_pipeline(SimpleImputer(strategy='median', add_indicator=True), StandardScaler()), num),
        ('cat', OneHotEncoder(handle_unknown='ignore', min_frequency=5), cats),
        ('inter', StandardScaler(), inter),
    ])
    model = make_pipeline(pre, RidgeCV(alphas=np.logspace(-2, 3, 11))).fit(Xtr, np.log(ytr))
    return np.exp(model.predict(Xva))

BOOST = dict(learning_rate=0.05, max_iter=600, max_leaf_nodes=31, min_samples_leaf=20, l2_regularization=1.0, max_features=0.5)

def to_cat(X, levels, cols):
    out = X[cols].copy()
    for c in CAT:
        v = out[c].astype(str)
        out[c] = pd.Categorical(v.where(v.isin(levels[c])), categories=levels[c])
    return out

def boosting_predict(Xtr, ytr, Xva, R, seed):
    cols = model_numeric(Xtr, R) + CAT
    levels = {c: sorted(Xtr[c].astype(str).unique()) for c in CAT}
    C_tr, C_va = to_cat(Xtr, levels, cols), to_cat(Xva, levels, cols)
    area_tr, area_va = Xtr['total_square'].values, Xva['total_square'].values
    ppm = ytr / area_tr
    settings = dict(BOOST, categorical_features='from_dtype', random_state=seed)
    b = HistGradientBoostingRegressor(loss='squared_error', **settings).fit(C_tr, np.log(ppm))
    pred_b = np.exp(b.predict(C_va)) * area_va
    c = HistGradientBoostingRegressor(loss='absolute_error', **settings).fit(C_tr, ppm, sample_weight=area_tr)
    pred_c = c.predict(C_va) * area_va
    return (pred_b + pred_c) / 2

def bagged_boosting(Xtr, ytr, Xva, R):
    return np.mean([boosting_predict(Xtr, ytr, Xva, R, seed=j) for j in range(BAG_SEEDS)], axis=0)

def forest_predict(Xtr, ytr, Xva, R, seed):
    cols = model_numeric(Xtr, R)
    def dummies(X, columns):
        D = pd.get_dummies(X[CAT].astype(str), dtype=float)
        return pd.concat([X[cols].astype(float), D], axis=1)
    A = dummies(Xtr, cols)
    B = dummies(Xva, cols).reindex(columns=A.columns, fill_value=0.0)
    ppm = ytr / Xtr['total_square'].values
    model = RandomForestRegressor(n_estimators=500, min_samples_leaf=2, max_features=0.4,
                                  random_state=seed, n_jobs=-1)
    model.fit(A.fillna(-1), np.log(ppm))
    return np.exp(model.predict(B.fillna(-1))) * Xva['total_square'].values

def trees_predict(Xtr, ytr, Xva, R, seed):
    boost = bagged_boosting(Xtr, ytr, Xva, R)
    forest = forest_predict(Xtr, ytr, Xva, R, seed)
    return (1 - FOREST_WEIGHT) * boost + FOREST_WEIGHT * forest, boost, forest

# ## Comparables (twin flats)
# A comparable is a training flat that is the same flat as the one being predicted.
# Its key is district, total area, current floor, floor total, rooms, bedrooms and toilets, joined into one text string.
# Only training flats whose area was really recorded and whose district is known can be twins.
# Each key gets the median training price of its flats. A test or validation flat with that key takes that median.
# Example: a test flat in Vake with 58 m2, 2 rooms, 2 bedrooms, 1 toilet and floor 4 of 9 matches three training listings.
# If their median is 250,000 GEL, that is its comparable price. The final prediction then mixes it with the model.
# Weight 0.9 on the comparable and 0.1 on the model gives 0.1 x 280,000 + 0.9 x 250,000 = 253,000 for a model prediction of 280,000.
# Coverage is small: about 7.8% of validation flats and 9.1% of test flats have a twin.
# Caveat: a blank field filled with a median can create a match that is weaker than an exact one.

def comparable_prices(Xtr, ytr, Xva):
    usable_tr = (Xtr['total_square_missing'] == 0) & (Xtr['dist'] != 'unknown')
    prices = pd.Series(ytr[usable_tr.values], index=same_flat_key(Xtr[usable_tr]).values).dropna().groupby(level=0).median()
    usable_va = ((Xva['total_square_missing'] == 0) & (Xva['dist'] != 'unknown')).values
    keys = same_flat_key(Xva).values
    out = np.full(len(Xva), np.nan)
    hit = usable_va & pd.Series(keys).isin(prices.index).values
    out[hit] = prices.reindex(keys[hit]).values
    return out

def combine(ridge, trees, comp, rw, cw=0.5):
    blend = rw * ridge + (1 - rw) * trees
    return np.where(np.isnan(comp), blend, (1 - cw) * blend + cw * comp)
