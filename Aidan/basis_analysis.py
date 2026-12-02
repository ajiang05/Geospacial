"""USDA cash-minus-futures basis versus weekly Illinois River freight.

Run from the project directory: python basis_analysis.py
No ETF downloads are required. Network failures never produce empirical results.
"""
from pathlib import Path
import json
import math
from datetime import datetime, timezone
import argparse
import numpy as np
import pandas as pd
import requests

BASIS_URL = 'https://agtransport.usda.gov/resource/v85y-3hep.csv'
FREIGHT_URL = 'https://agtransport.usda.gov/resource/deqi-uken.csv'
OUT = Path('outputs/basis')
CACHE = Path('data/cache')


class BasisDataUnavailable(RuntimeError):
    pass


def fetch_csv(dataset, url, order, refresh=False, csv_path=None):
    path = Path(csv_path) if csv_path else CACHE / f'usda_{dataset}.csv'
    if path.exists() and (csv_path or not refresh):
        return pd.read_csv(path), str(path)
    if csv_path:
        raise BasisDataUnavailable(f'CSV does not exist: {path}')
    pages, offset = [], 0
    try:
        while True:
            response = requests.get(url, params={'$order': order, '$limit': 10000,
                                                 '$offset': offset}, timeout=30)
            response.raise_for_status()
            from io import StringIO
            page = pd.read_csv(StringIO(response.text))
            pages.append(page)
            if len(page) < 10000:
                break
            offset += 10000
        frame = pd.concat(pages, ignore_index=True)
        if frame.empty:
            raise ValueError('Empty USDA response')
        CACHE.mkdir(parents=True, exist_ok=True)
        frame.to_csv(path, index=False)
        return frame, str(path)
    except (requests.RequestException, ValueError) as exc:
        raise BasisDataUnavailable(f'Cannot download {dataset}: {exc}') from exc


def clean(frame):
    frame = frame.rename(columns=lambda c: str(c).strip().lower().replace(' ', '_'))
    frame['date'] = pd.to_datetime(frame['date'], utc=True, errors='raise').dt.tz_localize(None).dt.normalize()
    return frame


def hac(y, X, lags=4):
    a, b = X.to_numpy(float), y.to_numpy(float)
    n, k = a.shape
    if n <= k + 10 or np.linalg.matrix_rank(a) < k:
        raise ValueError('Insufficient data or singular model')
    beta = np.linalg.lstsq(a, b, rcond=None)[0]
    scores = a * (b - a @ beta)[:, None]
    meat = scores.T @ scores
    for lag in range(1, lags + 1):
        j = X.index.get_indexer(X.index - pd.Timedelta(weeks=lag))
        ok = j >= 0
        cross = scores[ok].T @ scores[j[ok]]
        meat += (1 - lag / (lags + 1)) * (cross + cross.T)
    bread = np.linalg.inv(a.T @ a)
    se = np.sqrt(np.maximum(np.diag(bread @ meat @ bread * n / (n-k)), 0))
    p = [math.erfc(abs(v/s) / np.sqrt(2)) if s > 0 else np.nan for v, s in zip(beta, se)]
    return pd.Series(beta, X.columns), pd.Series(se, X.columns), pd.Series(p, X.columns)


def qvalues(values):
    p = np.asarray(values, float)
    q = np.full(len(p), np.nan)
    ids = np.flatnonzero(np.isfinite(p))
    ids = ids[np.argsort(p[ids])]
    if len(ids):
        q[ids] = np.minimum(1, np.minimum.accumulate(
            (p[ids] * len(ids) / np.arange(1, len(ids)+1))[::-1])[::-1])
    return q


def prepare_basis(raw, freight_raw, start, end, markets=('Illinois',)):
    basis, freight = clean(raw), clean(freight_raw)
    required = {'date','market_name','market_type','commodity','bid','futures_price','basis','contract_month'}
    if not required <= set(basis):
        raise ValueError(f'Basis CSV missing columns: {sorted(required - set(basis))}')
    b = basis.loc[basis.market_name.isin(markets) & basis.market_type.eq('Elevator Bid')
                  & basis.commodity.isin(['Corn','Soybeans'])
                  & basis.date.ge(pd.Timestamp(start)) & basis.date.lt(pd.Timestamp(end))].copy()
    if b.empty:
        raise ValueError('No inland corn/soybean basis observations match the chosen sample.')
    if b.duplicated(['date','market_name','commodity']).any():
        raise ValueError('Duplicate basis date/market/commodity observations; resolve source overlaps.')
    for col in ['bid','futures_price','basis']:
        b[col] = pd.to_numeric(b[col], errors='coerce')
    b['computed_basis'] = b.bid - b.futures_price
    b['identity_error'] = (b.computed_basis - b.basis).abs()
    b['invalid_price'] = b.bid.le(0) | b.futures_price.le(0)
    b['contract_month'] = b.contract_month.astype('string').str.strip().str[:3].str.title()
    allowed = {'Corn': ['Mar','May','Jul','Sep','Dec'],
               'Soybeans': ['Jan','Mar','May','Jul','Aug','Sep','Nov']}
    b['invalid_contract_month'] = [pd.isna(m) or m not in allowed[c]
                                   for c,m in zip(b.commodity,b.contract_month)]
    b['usable'] = (b.identity_error.le(.005) & ~b.invalid_price & ~b.invalid_contract_month
                   & b[['bid','futures_price','basis']].notna().all(axis=1))
    cutoff = min(pd.Timestamp(end) - pd.Timedelta(days=1), pd.Timestamp.now().normalize())
    cutoff -= pd.Timedelta(days=(cutoff.weekday()-4) % 7)
    if cutoff >= pd.Timestamp.now().normalize():
        cutoff -= pd.Timedelta(weeks=1)
    grid = pd.date_range(start, cutoff, freq='W-FRI', name='date')
    f = freight.loc[freight.location.isin(['Illinois River','Lower Illinois','Illinois'])].copy()
    if f.date.duplicated().any():
        raise ValueError('Duplicate Illinois freight dates')
    f['rate'] = pd.to_numeric(f.rate, errors='coerce').where(lambda s: s > 0)
    # Friday basis and that week's Tuesday freight are descriptive same-week observations.
    f = f.loc[f.date.ge(pd.Timestamp(start)) & f.date.lt(pd.Timestamp(end))]
    weekly_f = (f.set_index('date').rate * 4.64 / 100).resample('W-FRI').last().reindex(grid)
    series, audit = {}, []
    for (market, crop), part in b.groupby(['market_name','commodity']):
        part = part.sort_values('date').set_index('date')
        # Preserve the actual last row, even if it is invalid; never backfill an earlier quote.
        last = part.resample('W-FRI').apply(lambda x: x.iloc[-1] if len(x) else np.nan).reindex(grid)
        level = pd.to_numeric(last.computed_basis, errors='coerce').where(last.usable.eq(True))
        same_contract = last.contract_month.eq(last.contract_month.shift(1)).fillna(False)
        delta = level.diff().where(same_contract)
        name = f'{market}_{crop}'
        series[name] = pd.DataFrame({'basis': level, 'basis_change': delta,
                                     'contract_month': last.contract_month,
                                     'roll_week': ~same_contract,
                                     'freight': weekly_f, 'freight_change': weekly_f.diff()}, index=grid)
        valid = level.dropna()
        audit.append({'target': name, 'raw_rows': len(part), 'usable_level_weeks': level.count(),
                      'usable_change_weeks': delta.count(),
                      'first_valid': valid.index.min(), 'last_valid': valid.index.max(),
                      'identity_mismatches': int(part.identity_error.gt(.005).sum()),
                      'invalid_contract_months': int(part.invalid_contract_month.sum()),
                      'roll_or_missing_transition_weeks': int((level.diff().notna() & ~same_contract).sum())})
    return series, pd.DataFrame(audit), b


def fit_relationships(series, min_obs=104, train_fraction=.7, buffers=(1,2)):
    rows, forecasts = [], []
    for name, frame in series.items():
        y = frame.basis_change
        # Change in dollars/bushel versus change in dollars/short ton.
        # Month effects control a simple harvest pattern; own lag absorbs persistence.
        months = pd.get_dummies(pd.Series(frame.index.month, index=frame.index),
                                 prefix='month', drop_first=True, dtype=float)
        for lead in [0,2,3]:
            d = pd.concat([y.rename('y'), frame.freight_change.shift(lead).rename('x'),
                           y.shift(1).rename('own_lag'), months], axis=1).dropna()
            if len(d) < min_obs:
                rows.append({'target':name,'test':'association','lead_weeks':lead,'n':len(d),
                             'status':'insufficient observations'})
                continue
            X = d.drop(columns='y').copy(); X.insert(0,'const',1.)
            X = X.loc[:, X.nunique().gt(1) | X.columns.to_series().eq('const')]
            coef,se,p = hac(d.y,X)
            rows.append({'target':name,'test':'association','lead_weeks':lead,'n':len(d),
                         'status':'estimated','correlation':d.x.corr(d.y),
                         'beta':coef['x'],'ci95_low':coef['x']-1.96*se['x'],
                         'ci95_high':coef['x']+1.96*se['x'],'p_hac':p['x']})
        split = frame.index[int(len(frame)*train_fraction)]
        for buffer in buffers:
            lag = 1 + buffer
            # Basis itself may be published with a delay: own lag receives the same buffer.
            d = pd.concat([y.rename('y'),frame.freight_change.shift(lag).rename('x'),
                           y.shift(lag).rename('own_lag'),months],axis=1).dropna()
            train, test = d.loc[d.index < split], d.loc[d.index >= split]
            if len(train)<min_obs or len(test)<26:
                rows.append({'target':name,'test':'holdout','lead_weeks':lag,'n':len(d),
                             'status':'insufficient observations'})
                continue
            X=d.drop(columns='y').copy(); X.insert(0,'const',1.)
            X=X.loc[:,X.loc[train.index].nunique().gt(1) | X.columns.to_series().eq('const')]
            base=X.columns.drop('x')
            coef,se,p=hac(train.y,X.loc[train.index])
            baseline,_,_=hac(train.y,X.loc[train.index,base])
            pred=X.loc[test.index] @ coef
            pred_base=X.loc[test.index,base] @ baseline
            mse=((test.y-pred)**2).mean(); mse_base=((test.y-pred_base)**2).mean()
            rows.append({'target':name,'test':'holdout','lead_weeks':lag,'n':len(d),
                         'status':'estimated','train_n':len(train),'test_n':len(test),
                         'split_date':str(split.date()),'beta':coef['x'],
                         'ci95_low':coef['x']-1.96*se['x'],'ci95_high':coef['x']+1.96*se['x'],
                         'p_hac':p['x'],'baseline_rmse':np.sqrt(mse_base),'freight_rmse':np.sqrt(mse),
                         'incremental_test_r2':1-mse/mse_base if mse_base>0 else np.nan})
            forecasts.append(pd.DataFrame({'target':name,'lead_weeks':lag,'actual':test.y,
                                           'baseline':pred_base,'with_freight':pred}))
    results=pd.DataFrame(rows)
    if 'p_hac' in results:
        results['q_bh_all_tests']=qvalues(results.p_hac)
    return results,pd.concat(forecasts).rename_axis('date') if forecasts else pd.DataFrame()


def run(start='2012-01-01', end=None, basis_csv=None, refresh=False):
    end=end or str(pd.Timestamp.now().date())
    OUT.mkdir(parents=True,exist_ok=True)
    manifest={'run_utc':datetime.now(timezone.utc).isoformat(),'start':start,'end_exclusive':end,
              'basis_source':BASIS_URL,'route':'Illinois River','markets':['Illinois'],
              'status':'pending','units':'basis USD/bushel; freight USD/short ton',
              'timing':'reported observation weeks; prediction lags 2 and 3 weeks, assumed publication buffers',
              'roll_rule':'exclude basis differences across changes in reported contract month',
              'limitations':'No historical publication timestamps or futures contract year; state-level bids, not individual elevators.'}
    try:
        raw,basis_path=fetch_csv('v85y-3hep',BASIS_URL,'date,market_name,commodity,market_type',refresh,basis_csv)
        freight,freight_path=fetch_csv('deqi-uken',FREIGHT_URL,'date,location',refresh)
        series,audit,validated=prepare_basis(raw,freight,start,end)
        results,forecasts=fit_relationships(series)
        audit.to_csv(OUT/'data_audit.csv',index=False)
        validated.to_csv(OUT/'validated_observations.csv',index=False)
        pd.concat(series,names=['target','date']).to_csv(OUT/'weekly_basis.csv')
        results.to_csv(OUT/'models.csv',index=False)
        forecasts.to_csv(OUT/'holdout_forecasts.csv')
        estimated_models=int(results.status.eq('estimated').sum())
        manifest.update(status='complete' if estimated_models else 'insufficient_data',
                        basis_input=basis_path,freight_input=freight_path,
                        estimated_models=estimated_models)
        report=['# Cash basis and barge freight', '', f'Sample requested: {start} through {end} (exclusive).',
                '', 'Basis = USDA inland cash bid minus its paired, contemporaneously reported futures price.',
                'Contract-switch weeks are excluded from changes. No future realized price is used.', '']
        for row in results.to_dict('records'):
            if row['status']!='estimated':
                report.append(f"- {row['target']}, {row['test']}, lag {row['lead_weeks']}: insufficient observations ({row['n']}).")
                continue
            statement=(f"- {row['target']}, {row['test']}, freight lead {row['lead_weeks']} weeks: "
                       f"coefficient {row['beta']:.5f} USD/bushel per USD/ton, "
                       f"95% interval [{row['ci95_low']:.5f}, {row['ci95_high']:.5f}], "
                       f"HAC p={row['p_hac']:.4f}, adjusted q={row['q_bh_all_tests']:.4f}.")
            if row['test']=='holdout':
                statement+=f" Holdout incremental R²={row['incremental_test_r2']:.2%}."
            report.append(statement)
        report+=['','Interpretation: a negative coefficient means higher freight is associated with weaker inland basis.',
                 'Associations do not establish causality. Forecasts use assumed release buffers, not verified historical vintages.',
                 'Check data_audit.csv for missing prices, inconsistent basis identities, and invalid contract-month labels.']
    except BasisDataUnavailable as exc:
        manifest.update(status='blocked_data_download',reason=str(exc))
        report=['# Cash basis analysis: awaiting data','',
                'The analysis is implemented, but no empirical basis findings were obtained in this run.',
                'A network/DNS restriction prevented downloading the USDA historical basis dataset.',
                '', 'Run `.venv/bin/python basis_analysis.py` from a terminal with internet access.',
                'Alternatively export the full Grain Basis dataset (v85y-3hep) as CSV and run',
                '`.venv/bin/python basis_analysis.py --basis-csv /path/to/basis.csv`.',
                '', 'Existing ETF results remain separate and do not answer the cash-basis question.',
                '', f'Download error: {exc}']
        results=pd.DataFrame(); series={}; audit=pd.DataFrame()
    (OUT/'run_manifest.json').write_text(json.dumps(manifest,indent=2))
    (OUT/'findings.md').write_text('\n'.join(report)+'\n')
    return manifest,series,audit,results


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--basis-csv')
    parser.add_argument('--refresh',action='store_true')
    parser.add_argument('--start',default='2012-01-01')
    parser.add_argument('--end')
    args=parser.parse_args()
    manifest,*_=run(start=args.start,end=args.end,basis_csv=args.basis_csv,refresh=args.refresh)
    print((OUT/'findings.md').read_text())
    raise SystemExit(0 if manifest['status']=='complete' else 2)
