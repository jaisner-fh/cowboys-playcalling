"""4th-and-short play-choice grade with formation as part of the call:
QB sneak, run from shotgun, run from under center, pass from shotgun, pass from under center."""
import sys, pandas as pd, numpy as np, warnings; warnings.filterwarnings('ignore')
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import KFold
a = pd.read_parquet(sys.argv[1]); OUT = sys.argv[2]
a = a[a.shotgun.notna()].copy()
a['call5'] = np.where(a.call == 'sneak', 'sneak', a.call + np.where(a.shotgun == 1, '_gun', '_uc'))
CALLS = ['sneak','run_gun','run_uc','pass_gun','pass_uc']
if 'qb_location' in a.columns:
    q = a[a.qb_location.notna() & (a.shotgun == 0) & (a.call != 'sneak')]
    print('check: share of "under center" non-sneak snaps that FTN charts as pistol (2022+):', round((q.qb_location == 'P').mean(), 3))
cat = ['dn','ytg','zone','boxc','era']; num = ['score_differential','half_seconds_remaining','wp','late_trail']
ms = {}
for c in CALLS:
    d = a[a.call5 == c]
    ct = ColumnTransformer([('c', OneHotEncoder(handle_unknown='ignore'), cat), ('n', StandardScaler(), num)])
    ms[c] = make_pipeline(ct, LogisticRegression(max_iter=2000)).fit(d, d.conv)
print('\nplays by call:', a.call5.value_counts().to_dict())
for dn in ('3','4'):
    for y in ('1','2'):
        z = a[(a.dn == dn) & (a.ytg == y)]
        lab = f'4th & {y}' if dn == '4' else f'3rd & {y}'
        print(f'adjusted conversion {lab}:', {c: round(ms[c].predict_proba(z)[:, 1].mean(), 3) for c in CALLS}, '| n by call', z.call5.value_counts().to_dict())
f = a[a.down == 4].copy()
for c in CALLS: f['p_' + c] = ms[c].predict_proba(f)[:, 1]
feat = ['yardline_100','ydstogo','score_differential','game_seconds_remaining','half_seconds_remaining','posteam_timeouts_remaining','defteam_timeouts_remaining','wp','conv'] + ['is_' + c for c in CALLS]
for c in CALLS: f['is_' + c] = (f.call5 == c).astype(int)
X = f[feat].astype(float); y = f.wp_post.values
post = {(cv, c): np.zeros(len(f)) for cv in (0, 1) for c in CALLS}
for tr, te in KFold(5, shuffle=True, random_state=0).split(X):
    g = HistGradientBoostingRegressor(max_depth=4, learning_rate=0.05, max_iter=400, min_samples_leaf=30, random_state=0).fit(X.iloc[tr], y[tr])
    for cv in (0, 1):
        for c in CALLS:
            Z = X.iloc[te].copy(); Z['conv'] = cv
            for k in CALLS: Z['is_' + k] = int(k == c)
            post[(cv, c)][te] = np.clip(g.predict(Z), 0, 1)
swing = post[(1, 'run_uc')] - post[(0, 'run_uc')]
one = (f.ytg == '1').values
for c in CALLS:
    p = f['p_' + c].values.copy()
    # inches adjustment from 2017 tracking, 4th & 1 only: sneaks sit ~0.33 yd closer, passes ~0.25 yd farther than handoffs
    if c == 'sneak': p = p - np.where(one, 0.014, 0)
    if c.startswith('pass'): p = p + np.where(one, 0.008, 0)
    f['ewp_' + c] = p * post[(1, c)] + (1 - p) * post[(0, c)]
opts1 = ['ewp_' + c for c in CALLS]; opts2 = ['ewp_' + c for c in CALLS if c != 'sneak']
f['ewp_best'] = np.where(one, f[opts1].max(axis=1), f[opts2].max(axis=1))
f['best'] = np.where(one, f[opts1].idxmax(axis=1), f[opts2].idxmax(axis=1)).astype(str)
f['best'] = f.best.str[4:]
f['ewp_chosen'] = [f.at[i, 'ewp_' + c] for i, c in zip(f.index, f.call5)]
f['lost'] = (f.ewp_best - f.ewp_chosen) * 100
f.to_parquet(OUT)
print('\nbest call, 4th & 1:', f[one].best.value_counts().to_dict(), '| 4th & 2:', f[~one].best.value_counts().to_dict())
print('\nhow often each call is used on 4th down, and mean WP lost when used:')
print(f.groupby(['ytg','call5']).agg(n=('lost','size'), lost=('lost','mean')).round(2))
print('\nleague WP lost to play choice per season:', f.groupby('season').lost.sum().round(0).to_dict())
def tbl(df):
    t = df.groupby('posteam').agg(tries=('lost','size'), gun_pass=('call5', lambda c: (c == 'pass_gun').mean()), sneak=('call5', lambda c: (c == 'sneak').mean()), lost_per=('lost','mean'), lost_sum=('lost','sum'))
    t['rank_per'] = t.lost_per.rank(ascending=False, method='min').astype(int); t['rank_sum'] = t.lost_sum.rank(ascending=False, method='min').astype(int)
    return t.sort_values('lost_sum', ascending=False)
for lab, df in (('2025', f[f.season == 2025]), ('2026 thru wk13', f[f.season == 2026]), ('2025-26', f[f.season >= 2025])):
    t = tbl(df); print(f'\nTEAMS {lab} (median per try {t.lost_per.median():.2f})'); print(t.head(5).round(2)); print('DAL', t.loc['DAL'].round(2).to_dict())
d = f[(f.posteam == 'DAL') & (f.season >= 2025)].sort_values(['season','week','game_seconds_remaining'], ascending=[True, True, False])
cols = ['season','week','defteam','qtr','ydstogo','yardline_100','score_differential','call5','conv','best','lost'] + ['p_' + c for c in CALLS]
print('\nDALLAS'); print(d[cols].round(2).to_string(index=False))
