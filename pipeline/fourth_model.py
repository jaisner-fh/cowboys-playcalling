"""Conversion by call type on 3rd/4th & <=2, 2018-2026, with selection controls."""
import sys, pandas as pd, numpy as np, warnings; warnings.filterwarnings('ignore')
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
a = pd.read_parquet(sys.argv[1])
a['call'] = np.where(a['pass'] == 1, 'pass', np.where((a.call == 'qb_run') & (a.shotgun == 0), 'sneak', 'run'))
a['box_imputed'] = a.box.isna() & (a.season == a.season.max())
a.loc[a.box_imputed, 'box'] = 7  # charting lags a few days; use the typical short-yardage box until it arrives
a = a[a.wp.between(0.02, 0.98) & a.box.notna()].copy()
a['ytg'] = a.ydstogo.astype(int).clip(1, 2).astype(str)
a['zone'] = pd.cut(a.yardline_100, [0, 2, 5, 10, 50, 75, 100], labels=['g1-2','g3-5','g6-10','opp','own25-50','own<25']).astype(str)
a['boxc'] = a.box.clip(5, 9).astype(int).astype(str)
a['late_trail'] = ((a.half_seconds_remaining < 300) & (a.score_differential < 0)).astype(int)
a['era'] = np.where(a.season >= 2022, '22-26', '18-21')
a['dn'] = a.down.astype(int).astype(str)
a.to_parquet(sys.argv[2])
print('plays', len(a), '| 4th-down', (a.down == 4).sum())
print('\nRAW conversion by call'); print(a.groupby(['dn','ytg','call']).conv.agg(['mean','size']).unstack('call').round(2))
print('\nRAW by box count (both downs, ytg 1)'); print(a[a.ytg == '1'].groupby(['boxc','call']).conv.agg(['mean','size']).unstack('call').round(2))
print('\ncall share by box (ytg 1)'); print(pd.crosstab(a[a.ytg=='1'].boxc, a[a.ytg=='1'].call, normalize='index').round(2))

cat = ['dn','ytg','zone','boxc','era']; num = ['score_differential','half_seconds_remaining','wp','late_trail']
def design(extra_cat=(), extra_num=()):
    return ColumnTransformer([('c', OneHotEncoder(handle_unknown='ignore', drop='first'), list(cat) + list(extra_cat) + ['call']),
                              ('n', StandardScaler(), list(num) + list(extra_num))])
def gcomp(df, model, calls=('run','sneak','pass')):
    out = {}
    for c in calls:
        x = df.copy(); x['call'] = c; out[c] = model.predict_proba(x)[:, 1].mean()
    return out
# outcome model with call x down and call x ytg interactions via separate fits per call (flexible)
def fit_by_call(df, extra_cat=(), extra_num=()):
    ms = {}
    for c in ('run','sneak','pass'):
        d = df[df.call == c]
        ct = ColumnTransformer([('c', OneHotEncoder(handle_unknown='ignore'), list(cat) + list(extra_cat)), ('n', StandardScaler(), list(num) + list(extra_num))])
        ms[c] = make_pipeline(ct, LogisticRegression(C=1.0, max_iter=2000)).fit(d, d.conv)
    return ms
def cf(df, ms): return {c: ms[c].predict_proba(df)[:, 1] for c in ms}
ms = fit_by_call(a); p = cf(a, ms)
print('\nADJUSTED (g-computation, all plays put through each call):', {c: round(v.mean(), 3) for c, v in p.items()})
for dn in ('3','4'):
    for y in ('1','2'):
        m = ((a.dn == dn) & (a.ytg == y)).values
        print(f'  {dn}th & {y}' if dn=='4' else f'  3rd & {y}', {c: round(v[m].mean(), 3) for c, v in p.items()})
# AIPW with multinomial propensity
from sklearn.linear_model import LogisticRegression as LR
ct = ColumnTransformer([('c', OneHotEncoder(handle_unknown='ignore'), cat), ('n', StandardScaler(), num)])
ps = make_pipeline(ct, LR(max_iter=3000)).fit(a, a.call)
P = pd.DataFrame(ps.predict_proba(a), columns=ps.classes_, index=a.index).clip(0.02, 1)
aipw = {}
for c in ('run','sneak','pass'):
    ind = (a.call == c).astype(float).values
    aipw[c] = np.mean(p[c] + ind * (a.conv.values - p[c]) / P[c].values)
print('AIPW:', {c: round(v, 3) for c, v in aipw.items()})
print('propensity overlap: share with P(sneak)<.05', round((P['sneak'] < .05).mean(), 2), '| P(pass)<.05', round((P['pass'] < .05).mean(), 2))
# personnel check 2018-2025
b = a[a.n_wr.notna()].copy(); b['wrc'] = b.n_wr.clip(0, 4).astype(int).astype(str); b['tec'] = b.n_te.clip(0, 3).astype(int).astype(str); b['heavyol'] = (b.n_ol >= 6).astype(int)
ms0 = fit_by_call(b); ms1 = fit_by_call(b, extra_cat=('wrc','tec'), extra_num=('heavyol',))
print('\nPERSONNEL CHECK 2018-25  without:', {c: round(v.mean(), 3) for c, v in cf(b, ms0).items()}, ' with:', {c: round(v.mean(), 3) for c, v in cf(b, ms1).items()})
# by era
for e in ('18-21','22-26'):
    m = (a.era == e).values; print('era', e, {c: round(v[m].mean(), 3) for c, v in p.items()}, '| raw', a[a.era == e].groupby('call').conv.mean().round(3).to_dict())
# calibration of each call model on own plays
for c in ('run','sneak','pass'):
    d = a[a.call == c]; pr = p[c][(a.call == c).values]
    q = pd.qcut(pr, 5, duplicates='drop'); print('calib', c, pd.DataFrame({'pred': pr, 'obs': d.conv.values}).groupby(q).mean().round(2).values.tolist())
