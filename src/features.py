"""Location features and rules learned from a training part."""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from .cleaning import dstr
from .config import CENTRE, CLF_NUM, CONF, MATCH, MEASURES, PLACE_CATS, TAG_MIN_SHARE

GEO = None      # filled by load_reference
PLACE_NUM = []  # stays empty without a places file


def haversine(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371 * 2 * np.arcsin(np.sqrt(a))

def geo_table(coords, places):
    rows = []
    for k, (lat, lon) in coords.items():
        r = {'dist': k, 'dist_centre_km': float(haversine(lat, lon, *CENTRE))}
        for cat in PLACE_CATS if places is not None else []:
            p = places[places.category == cat]
            r[f'nearest_{cat}_km'] = float(haversine(lat, lon, p.lat.values, p.lon.values).min())
        for cat in ['park', 'school', 'metro'] if places is not None else []:
            p = places[places.category == cat]
            r[f'count_{cat}_1km'] = int((haversine(lat, lon, p.lat.values, p.lon.values) <= 1.0).sum())
        rows.append(r)
    return pd.DataFrame(rows).set_index('dist')


def load_reference(train_raw, test_raw, places_file):
    """Build district coordinates and, if places_file exists, nearby-place features."""
    global GEO, PLACE_NUM
    coords = {}
    for raw in (train_raw, test_raw):
        for lst in raw['district']:
            if isinstance(lst, list) and len(lst):
                d = lst[0]
                lon, lat = d['coordinates'].split(';')
                coords[dstr(d['id'])] = (float(lat), float(lon))
    places = None
    if places_file.is_file():
        places = pd.read_csv(places_file).dropna(subset=['lat', 'lon'])
    else:
        print('No places file found: running without nearby-place features.')
    GEO = geo_table(coords, places)
    PLACE_NUM = [c for c in GEO.columns if c != 'dist_centre_km']


def fill_district(d, R):
    d = d.copy()
    recorded = d['dist'] != 'unknown'
    lk = d[MATCH].merge(R['dist_lookup'], on=MATCH, how='left')['dist_match'].values
    dist = d['dist'].where(recorded, pd.Series(lk, index=d.index))
    d['district_imputed'] = (~recorded & dist.notna()).astype(int)
    d['dist'] = dist.fillna('unknown')
    return d

def size_class(s):
    return pd.cut(s, bins=[0, 40, 60, 80, 120, np.inf], labels=['<40', '40-60', '60-80', '80-120', '120+']).astype(str)

def clf_matrix(f, R):
    X = f[R['clf_feats']].astype(float).copy()
    codes = {c: i for i, c in enumerate(R['dist_cats'])}
    X['dist_code'] = f['dist'].map(lambda v: codes.get(v, len(codes))).astype(float)
    return X

def fill_square(f, R):
    return f['total_square'].fillna(f['dist'].map(R['sq_dist'])).fillna(R['sq_global'])

def fit_rules(d):
    R = {}
    known = d[d['dist'] != 'unknown']
    R['dist_lookup'] = (known.groupby(MATCH, dropna=False)['dist'].agg(lambda s: s.mode().iloc[0])
                        .reset_index().rename(columns={'dist': 'dist_match'}))
    f = fill_district(d, R)
    R['dist_cats'] = sorted(f['dist'].unique())
    k = f[f['status_raw'].notna()]
    R['status_lookup'] = (k.groupby(MATCH + ['dist'], dropna=False)['status_raw'].agg(lambda s: s.mode().iloc[0])
                          .reset_index().rename(columns={'status_raw': 'status_match'}))
    R['clf_feats'] = [c for c in CLF_NUM if f[c].nunique(dropna=True) >= 2]
    m = f['status_raw'].notna()
    R['clf'] = HistGradientBoostingClassifier(random_state=0, categorical_features=[len(R['clf_feats'])]).fit(
        clf_matrix(f[m], R), f.loc[m, 'status_raw'].astype(str))
    obs = f['total_square'].notna()
    R['sq_dist'] = f[obs].groupby('dist')['total_square'].median()
    R['sq_global'] = f.loc[obs, 'total_square'].median()
    f['total_square'] = fill_square(f, R)
    f['size_cls'] = size_class(f['total_square'])
    R['meas'] = {}
    for c in MEASURES:
        o = d[c].notna().values
        g = f[o]
        R['meas'][c] = {'dist_size': g.groupby(['dist', 'size_cls'])[c].median(),
                        'size': g.groupby('size_cls')[c].median(), 'global': g[c].median()}
    R['raions'] = sorted(d['raion'].unique())
    R['tags'] = sorted(t for t, n in pd.Series([t for s in d['tags'] for t in s]).value_counts().items()
                       if n / len(d) >= TAG_MIN_SHARE)
    return R

def tag_matrix(f, R):
    return pd.DataFrame({f'tag_{t}': f['tags'].map(lambda s: int(t in s)).values for t in R['tags']}, index=f.index)

def apply_rules(d, R):
    f = fill_district(d, R)
    rec = f['status_raw'].notna()
    lk = f[MATCH + ['dist']].merge(R['status_lookup'], on=MATCH + ['dist'], how='left')['status_match'].values
    st = f['status_raw'].where(rec, pd.Series(lk, index=f.index))
    f['status_imputed'] = (~rec & st.notna()).astype(int)
    rem = st.isna()
    if rem.any():
        p = R['clf'].predict_proba(clf_matrix(f[rem], R))
        conf = p.max(axis=1) >= CONF
        pred = R['clf'].classes_[p.argmax(axis=1)]
        idx = st.index[rem]
        st.loc[idx[conf]] = pred[conf]
        st.loc[idx[~conf]] = 'missing'
        f.loc[idx[conf], 'status_imputed'] = 1
    f['status'] = st.fillna('missing').astype(str)

    f['total_square_missing'] = f['total_square'].isna().astype(int)
    f['total_square'] = fill_square(f, R)
    f['size_cls'] = size_class(f['total_square'])
    for c in MEASURES:
        f[c + '_missing'] = f[c].isna().astype(int)
        m = R['meas'][c]
        ds = pd.Series(m['dist_size'].reindex(pd.MultiIndex.from_frame(f[['dist', 'size_cls']])).values, index=f.index)
        sz = pd.Series(m['size'].reindex(f['size_cls']).values, index=f.index)
        f[c] = f[c].fillna(ds).fillna(sz).fillna(m['global'])

    f['has_balcony'] = ((f['balcony_area'].fillna(0) > 0) | (f['balcony_count'].fillna(0) > 0)).astype(int)
    f['has_veranda'] = (f['veranda_area'].fillna(0) > 0).astype(int)
    f['has_loggia'] = (f['loggia_area'].fillna(0) > 0).astype(int)
    for c in ['balcony_area', 'balcony_count', 'veranda_area', 'loggia_area']:
        f[c] = f[c].fillna(0)

    for c in ['dist_centre_km'] + PLACE_NUM:
        f[c] = f['dist'].map(GEO[c]).astype(float)
    zone = pd.cut(f['dist_centre_km'], bins=[0, 3, 7, 11, np.inf], right=False,
                  labels=['0-3km', '3-7km', '7-11km', '11km+']).astype(str).values
    f['centre_zone'] = np.where(f['dist_centre_km'].isna(), 'unknown', zone)
    f['log_area'] = np.log(f['total_square'])
    f['area_per_room'] = f['total_square'] / f['rooms'].where(f['rooms'] > 0)
    f['floor_ratio'] = f['floor_current'] / f['floor_total'].where(f['floor_total'] > 0)
    f['is_ground_floor'] = (f['floor_current'] == 1).astype(int)
    f['is_top_floor'] = (f['floor_current'] == f['floor_total']).astype(int)
    for r in R['raions']:
        f[f'log_area_x_{r}'] = f['log_area'] * (f['raion'] == r).astype(float)
    f = pd.concat([f, tag_matrix(f, R)], axis=1)
    return f

def interaction_cols(R):
    return [f'log_area_x_{r}' for r in R['raions']]
