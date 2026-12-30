"""Parsing, value cleaning, duplicates and price errors."""
import json

import numpy as np
import pandas as pd

from .config import NUMERIC, PARAM_SYNONYMS, SAME_FLAT, USD_TO_GEL, ZERO_MISSING

def dstr(v):
    return str(int(v)) if pd.notna(v) else np.nan

def parse(raw):
    df = pd.DataFrame({'id': raw['id'].values})
    dist_nested = raw['district'].apply(lambda d: d[0]['id'] if isinstance(d, list) and len(d) else np.nan)
    raion_nested = raw['district'].apply(lambda d: d[0]['parent_id'] if isinstance(d, list) and len(d) else np.nan)
    dist_id = pd.to_numeric(raw['district_id'], errors='coerce').replace(0, np.nan)
    df['dist_raw'] = dist_nested.fillna(dist_id).map(dstr).values
    df['raion_raw'] = raion_nested.map(dstr).values
    coords = raw['district'].apply(lambda d: d[0]['coordinates'] if isinstance(d, list) and len(d) else None)
    lon_lat = coords.map(lambda s: tuple(float(x) for x in s.split(';')) if isinstance(s, str) else (np.nan, np.nan))
    df['lon'] = [t[0] for t in lon_lat]
    df['lat'] = [t[1] for t in lon_lat]
    df['ceiling_height'] = (raw['ceiling_height'].astype(str).str.replace(',', '.', regex=False)
                            .str.extract(r'(\d+(?:\.\d+)?)')[0].astype(float).values)
    for c in NUMERIC:
        df[c] = pd.to_numeric(raw[c], errors='coerce').values
    status = raw['prop_status_name']
    df['status_raw'] = status.where(status.notna() & (status != '')).values
    # tags: mapped to the old ids; listing_seq = smallest tag-entry id (the date proxy)
    df['tags'] = raw['params'].apply(lambda l: frozenset(PARAM_SYNONYMS.get(int(p['param_id']), int(p['param_id'])) for p in l)
                                     if isinstance(l, list) else frozenset()).values
    df['listing_seq'] = raw['params'].apply(lambda l: min(p['id'] for p in l) if isinstance(l, list) and len(l) else np.nan).values
    df['tag_ids'] = df['tags'].map(lambda s: tuple(sorted(s)))
    return df

def clean_values(df, keep_values=False):
    # keep_values=True (test): flags are set, but the submitted values are left exactly as received
    d = df.copy()
    for c in ZERO_MISSING:
        d.loc[d[c] == 0, c] = np.nan
    ch = d['ceiling_height']
    ch = ch.where(~ch.between(200, 450), ch / 100)
    d['ceiling_height'] = ch.where(ch.between(2.0, 4.5) | ch.isna())
    # impossible area: missing and flagged
    per_room = d['total_square'] / d['rooms'].where(d['rooms'] > 0)
    bad_area = (d['total_square'] < 10) | (d['total_square'] > 1000) | (per_room > 150) | (per_room < 8)
    d['area_flag'] = (bad_area.fillna(False)).astype(int)
    if not keep_values:
        d.loc[bad_area.fillna(False), 'total_square'] = np.nan
    # floor above total: total floors missing and flagged
    bad_floor = d['floor_current'] > d['floor_total']
    d['floor_flag'] = bad_floor.fillna(False).astype(int)
    if not keep_values:
        d.loc[bad_floor.fillna(False), 'floor_total'] = np.nan
    return d

def key_text(frame):
    f = frame.astype(object).where(frame.notna(), 'NA').astype(str)
    return pd.Series(['|'.join(r) for r in f.values], index=frame.index)

def same_flat_key(df):
    known = (df['dist'] != 'unknown') & df[['total_square', 'floor_current', 'floor_total', 'rooms', 'bedrooms']].notna().all(axis=1)
    return key_text(df[SAME_FLAT]).where(known)

def merge_duplicates(df):
    df = df.copy()
    keys = same_flat_key(df)
    to_drop = []
    for _, index in df.groupby(keys).groups.items():
        if len(index) < 2:
            continue
        group = df.loc[index].sort_values('listing_seq', ascending=False)
        prices_differ = group['price'].max() / group['price'].min() - 1 > 0.30
        if prices_differ and group['tag_ids'].nunique() > 1:
            continue                       # different units in one building: keep all
        newest = group.index[0]
        if pd.isna(df.at[newest, 'ceiling_height']) and group['ceiling_height'].notna().any():
            df.at[newest, 'ceiling_height'] = group['ceiling_height'].dropna().iloc[0]
        to_drop.extend(group.index[1:])
    return df.drop(index=to_drop)

def price_error_mask(df):
    real_area = df['total_square'].notna()
    log_ppsm = np.log(df['price'] / df['total_square']).where(real_area)
    by_dist = log_ppsm.groupby(df['dist']).median()
    dist_n = log_ppsm.groupby(df['dist']).count()
    by_raion = log_ppsm.groupby(df['raion']).median()
    expected = (df['dist'].map(by_dist[dist_n >= 8])
                .fillna(df['raion'].map(by_raion)).fillna(log_ppsm.median()))
    gap = np.log(df['price'] / df['total_square']) - expected
    dollars = (real_area & (df['price'] % 1000 == 0) & (gap < np.log(1 / 2))
               & (np.abs(gap + np.log(USD_TO_GEL)) < np.log(1.5)))
    placeholder = df['price'].map(lambda p: (len(str(int(p))) >= 6 and len(set(str(int(p)))) == 1) if pd.notna(p) else False)
    cheap = real_area & (gap < np.log(1 / 4)) & ~dollars
    return (dollars | placeholder.astype(bool) | cheap).fillna(False)

def clean_train_part(df):
    d = merge_duplicates(df)
    bad = price_error_mask(d)
    print(f'  duplicates merged/removed: {len(df) - len(d)} | price errors dropped: {int(bad.sum())}')
    return d[~bad].reset_index(drop=True)


def duplicate_groups(train_raw):
    """One group id per exact raw record, so that copies stay in the same fold."""
    sig = [json.dumps({**{k: v for k, v in r.items() if k not in ('id', 'full_price_gel', 'params')},
                       'params': sorted(p['param_id'] for p in r['params'])},
                      sort_keys=True, default=str, ensure_ascii=False) for r in train_raw.to_dict('records')]
    groups = pd.factorize(pd.Series(sig))[0]
    return groups
