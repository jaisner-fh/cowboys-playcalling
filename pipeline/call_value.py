"""Call-value model: expected EPA of each call given the situation and both teams' recent run/pass efficiency.
Mode 'test': train 2018-2024, evaluate on 2025-2026. Mode 'full': train 2018 through the latest week, score every 2026 snap."""
import sys, pandas as pd, numpy as np, warnings; warnings.filterwarnings('ignore')
from sklearn.ensemble import HistGradientBoostingRegressor
rng = np.random.default_rng(0)
a = pd.read_parquet(sys.argv[1]); MODE = sys.argv[2]; OUT = sys.argv[3]
a = a[a.down <= 3].copy()
a['ytg'] = a.ydstogo.clip(1, 20)
F = ['down','ytg','yardline_100','goal_to_go','score_differential','half_seconds_remaining','game_seconds_remaining','wp',
     'posteam_timeouts_remaining','defteam_timeouts_remaining','off_pass','off_rush','def_pass','def_rush','season']
CALLS = ['run_uc','run_gun','pass_uc','pass_gun','sneak']
def gbm(n_min): return HistGradientBoostingRegressor(max_depth=5, learning_rate=0.05, max_iter=600, min_samples_leaf=n_min, early_stopping=True, validation_fraction=0.15, n_iter_no_change=30, random_state=0)
tr = a[a.season <= 2024] if MODE == 'test' else a[a.season <= 2025]
te = a[a.season >= 2025].copy() if MODE == 'test' else a[a.season == 2026].copy()
ms = {}
for c in CALLS:
    d = tr[tr.call == c]
    ms[c] = gbm(400 if c != 'sneak' else 60).fit(d[F].astype(float), d.epa)
sit = gbm(400).fit(tr[F].astype(float), tr.epa)
X = te[F].astype(float)
# calibration: how much each call's prediction missed out of sample in 2025 (model fit on 2018-2024); refit each offseason
OFFSET = {'pass_gun': -0.022, 'pass_uc': -0.020, 'run_gun': 0.004, 'run_uc': 0.003, 'sneak': 0.002} if MODE != 'test' else {c: 0 for c in CALLS}
for c in CALLS: te['x_' + c] = ms[c].predict(X) + OFFSET[c]
te.loc[te.ydstogo > 2, 'x_sneak'] = np.nan
te['x_sit'] = sit.predict(X)
te['x_chosen'] = [te.at[i, 'x_' + c] for i, c in zip(te.index, te.call)]
opts = te[['x_' + c for c in CALLS]]
te['x_best'] = opts.max(axis=1); te['best'] = opts.idxmax(axis=1).str[2:]
te['call_value'] = te.x_chosen - te.x_sit          # vs what the average call is worth here
te['call_cost'] = te.x_best - te.x_chosen          # vs the best call here
te['execution'] = te.epa - te.x_chosen
te.to_parquet(OUT)
if MODE != 'test': print('scored', len(te), 'snaps'); sys.exit()

print(f'train 2018-24 {len(tr)} snaps | test 2025-26 {len(te)} snaps')
mse = lambda c: ((te.epa - te[c]) ** 2).mean()
print('mean squared error: league mean', round(((te.epa - tr.epa.mean()) ** 2).mean(), 4), '| situation only', round(mse('x_sit'), 4), '| call + situation', round(mse('x_chosen'), 4))
print('\nCALIBRATION by call (test): predicted vs actual EPA/play')
print(te.groupby('call').agg(n=('epa','size'), predicted=('x_chosen','mean'), actual=('epa','mean')).round(3))
for c in ('run_uc','pass_gun'):
    z = te[te.call == c]; q = pd.qcut(z.x_chosen, 5)
    print(f'   {c} by predicted quintile:', z.groupby(q, observed=True).agg(p=('x_chosen','mean'), a=('epa','mean')).round(3).values.tolist())
te['resid_sit'] = te.epa - te.x_sit
def boot_diff(x1, x0, n=3000):
    b = [rng.choice(x1, len(x1)).mean() - rng.choice(x0, len(x0)).mean() for _ in range(n)]; return np.percentile(b, [5, 95])
print('\nDO PREDICTED CALL GAPS SHOW UP IN ACTUAL RESULTS? (test, EPA/play above situation expectation)')
for lab, z in (('1st & 10', te[(te.down == 1) & (te.ydstogo == 10)]), ('2nd & 7-10', te[(te.down == 2) & te.ydstogo.between(7, 10)]),
               ('2nd & 1-3', te[(te.down == 2) & (te.ydstogo <= 3)]), ('3rd & 1-2', te[(te.down == 3) & (te.ydstogo <= 2)]), ('3rd & 5+', te[(te.down == 3) & (te.ydstogo >= 5)])):
    r = z.groupby('call').agg(n=('epa','size'), pred=('call_value','mean'), actual=('resid_sit','mean')).round(3)
    print(f'  {lab}:'); print(r[r.n >= 50].to_string())
print('\nFOLLOWING THE MODEL (test): snaps where the call matched the model\'s best call vs not, EPA above situation expectation')
f1, f0 = te[te.call == te.best].resid_sit.values, te[te.call != te.best].resid_sit.values
lo, hi = boot_diff(f1, f0)
print(f'  matched n={len(f1)} {f1.mean():+.3f} | not n={len(f0)} {f0.mean():+.3f} | edge {f1.mean()-f0.mean():+.3f} EPA/play, 90% [{lo:+.3f}, {hi:+.3f}]')
te['cost_bin'] = pd.cut(te.call_cost, [-0.001, 0.02, 0.05, 0.1, 0.2, 5])
print('  by predicted cost of the call made:', te.groupby('cost_bin', observed=True).agg(n=('epa','size'), pred_value=('call_value','mean'), actual=('resid_sit','mean')).round(3).to_string())
