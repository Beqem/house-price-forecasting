"""Cross-validate the model and predict the test file. Run: python train.py"""
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from src.cleaning import clean_train_part, clean_values, duplicate_groups, parse
from src.config import OUT, PLACES_FILE, RAW_TEST, RAW_TRAIN, SAMPLE_FILE, SEEDS
from src.features import apply_rules, fit_rules, load_reference
from src.models import combine, comparable_prices, ridge_predict, trees_predict

KS = [5]
GRID = np.round(np.arange(0, 1.01, 0.1), 1)


def load_data():
    for path in (RAW_TRAIN, RAW_TEST):
        if not path.is_file():
            raise FileNotFoundError(f'Missing input file: {path.resolve()}')
    train_raw, test_raw = pd.read_json(RAW_TRAIN), pd.read_json(RAW_TEST)
    tr, te = parse(train_raw), parse(test_raw)
    tr['price'] = train_raw['full_price_gel'].values
    tr_c = clean_values(tr).reset_index(drop=True)
    te_c = clean_values(te, keep_values=True).reset_index(drop=True)
    for frame in (tr_c, te_c):
        frame['dist'] = frame['dist_raw'].fillna('unknown')
        frame['raion'] = frame['raion_raw'].fillna('unknown')
    load_reference(train_raw, test_raw, PLACES_FILE)
    return tr_c, te_c, test_raw, duplicate_groups(train_raw)


def main():
    global tr_c, y_all, STRAT, NAN_ALL, groups
    OUT.mkdir(parents=True, exist_ok=True)
    tr_c, te_c, test_raw, groups = load_data()
    y_all = tr_c['price'].values
    STRAT = pd.qcut(tr_c['price'], 10, labels=False, duplicates='drop').values
    NAN_ALL = np.full(len(y_all), np.nan)

    RESULTS = {}
    for k in KS:
        folds, parts = run_cv(k)
        RW, CW, table, hit, rw, cw = evaluate_k(k, folds, parts)
        RESULTS[k] = dict(RW=RW, CW=CW, table=table, hit=hit, rw=rw, cw=cw)
        print(f'\n=== k = {k} ===')
        print('validation rows with a comparable (seed 0): %.1f%%' % (100 * hit))
        print('ridge weight curve:', {w: round(float(v)) for w, v in rw.items()})
        print('comparables weight curve:', {c: round(float(v)) for c, v in cw.items()})
        print(table.round(0).to_string())
        table.round(1).to_csv(OUT / f'cv_results_k{k}.csv')

    summary = pd.DataFrame({k: {'ridge weight': RESULTS[k]['RW'], 'comparables weight': RESULTS[k]['CW'],
                                'CV MAE FINAL (GEL)': RESULTS[k]['table'].iloc[-1]['CV MAE (GEL)'],
                                'validation rows with comparable': RESULTS[k]['hit']} for k in KS}).T
    print('\n=== summary ===')
    print(summary.round(3).to_string())
    summary.to_csv(OUT / 'summary_by_k.csv')

    RW_FINAL, CW_FINAL = RESULTS[5]['RW'], RESULTS[5]['CW']
    train_final = clean_train_part(tr_c)
    R_all = fit_rules(train_final)
    X_all = apply_rules(train_final, R_all)
    # Prediction input only: impossible raw areas are treated as missing (district-median area is used).
    # The submitted ids and the test file itself are not changed.
    te_model = te_c.copy()
    bad_area = te_model['area_flag'] == 1
    te_model.loc[bad_area, 'total_square'] = np.nan
    print('test rows whose area is replaced for prediction only:', int(bad_area.sum()))
    X_te = apply_rules(te_model, R_all)
    y_final = X_all['price'].values
    print('training rows used:', len(X_all), '| test rows predicted:', len(X_te))

    ridge_te = ridge_predict(X_all, y_final, X_te, R_all)
    trees_te, boost_te, forest_te = trees_predict(X_all, y_final, X_te, R_all, seed=0)
    comp_te = comparable_prices(X_all, y_final, X_te)

    lo, hi = X_all['total_square'].min(), X_all['total_square'].max()
    outside = ((X_te['total_square'] < lo) | (X_te['total_square'] > hi)).values
    rw_row = np.where(outside, 0.0, RW_FINAL)
    blend_te = rw_row * ridge_te + (1 - rw_row) * trees_te
    pred_te = np.where(np.isnan(comp_te), blend_te, (1 - CW_FINAL) * blend_te + CW_FINAL * comp_te)
    pred_te = np.clip(pred_te, y_final.min(), y_final.max())
    print('test rows with a comparable:', round(100 * np.mean(~np.isnan(comp_te)), 1), '%')
    print('test rows outside training area range (trees only):', int(outside.sum()))

    sub = pd.DataFrame({'id': te_c['id'].values, 'full_price_gel': pred_te})
    assert len(sub) == len(test_raw), 'row count changed'
    assert sub['id'].tolist() == test_raw['id'].tolist(), 'ids do not match test.json'
    assert sub['full_price_gel'].notna().all()
    if SAMPLE_FILE.is_file():
        sample = pd.read_csv(SAMPLE_FILE)
        assert list(sample.columns) == ['id', 'full_price_gel'], f'columns differ from sample: {list(sample.columns)}'
        assert sample['id'].tolist() == sub['id'].tolist(), 'ids or their order differ from sample_submission.csv'
    sub.to_csv(OUT / 'predictions.csv', index=False)
    print(sub['full_price_gel'].describe().round(0).to_string())
    print('saved predictions.csv:', len(sub), 'rows')


def make_folds(groups, k, seed):
    fold = np.zeros(len(groups), dtype=int)
    sgkf = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
    for f, (_, va) in enumerate(sgkf.split(np.zeros(len(groups)), STRAT, groups)):
        fold[va] = f
    return fold

def run_cv(k):
    folds = {s: make_folds(groups, k, s) for s in SEEDS}
    parts = {}
    for s in SEEDS:
        store = {n: np.full(len(tr_c), np.nan) for n in ['ridge', 'boost', 'forest', 'trees', 'comp']}
        for f in range(k):
            in_tr, in_va = folds[s] != f, folds[s] == f
            train_part = clean_train_part(tr_c[in_tr])
            R = fit_rules(train_part)
            Xtr = apply_rules(train_part, R)
            Xva = apply_rules(tr_c[in_va], R)
            ytr = Xtr['price'].values
            store['ridge'][in_va] = ridge_predict(Xtr, ytr, Xva, R)
            trees, boost, forest = trees_predict(Xtr, ytr, Xva, R, seed=s)
            store['trees'][in_va] = trees
            store['boost'][in_va] = boost
            store['forest'][in_va] = forest
            store['comp'][in_va] = comparable_prices(Xtr, ytr, Xva)
            print(f'k={k} seed {s} fold {f + 1}/{k} done', flush=True)
        parts[s] = store
    return folds, parts

def fold_mae(pred, folds, k):
    return np.array([np.mean(np.abs(y_all[folds[s] == f] - pred[s][folds[s] == f]))
                     for s in SEEDS for f in range(k)])

GRID = np.round(np.arange(0, 1.01, 0.1), 1)

def evaluate_k(k, folds, parts):
    rw = {w: fold_mae({s: combine(parts[s]['ridge'], parts[s]['trees'], NAN_ALL, w) for s in SEEDS}, folds, k).mean()
          for w in GRID}
    RW = float(min(rw, key=rw.get))
    cw = {c: fold_mae({s: combine(parts[s]['ridge'], parts[s]['trees'], parts[s]['comp'], RW, c) for s in SEEDS},
                      folds, k).mean() for c in GRID}
    CW = float(min(cw, key=cw.get))
    steps = {
        'Ridge alone': lambda p: p['ridge'],
        'Boosting alone ': lambda p: p['boost'],
        'Trees: 90% boosting + 10% forest': lambda p: p['trees'],
        f'Blend {RW:.0%} ridge + trees': lambda p: combine(p['ridge'], p['trees'], NAN_ALL, RW),
        f'FINAL: blend + comparables (w={CW})': lambda p: combine(p['ridge'], p['trees'], p['comp'], RW, CW),
    }
    rows = {}
    for name, fn in steps.items():
        m = fold_mae({s: fn(parts[s]) for s in SEEDS}, folds, k)
        rows[name] = {'CV MAE (GEL)': m.mean(), 'std across folds': m.std()}
    table = pd.DataFrame(rows).T
    hit = float(np.mean(~np.isnan(parts[SEEDS[0]]['comp'])))
    return RW, CW, table, hit, rw, cw


if __name__ == '__main__':
    main()
