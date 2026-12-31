"""Third and 3 or 4 where going on 4th down is worth more than kicking: how often each team runs, and how often it then goes for it.
Args: snaps.parquet  data_dir  site_data_dir  season
Going is valued by conversion rate and field position, kicking by what field goals and punts from that spot have been worth, both in
expected points and fit on past seasons only. QB runs, the last minute of each half and games under 5% or over 95% are left out."""
import sys, json, pandas as pd, numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
SNAPS, D, OUT, SEASON = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
cols = ['game_id','play_id','order_sequence','season','season_type','fixed_drive','down','ydstogo','yardline_100','play_type','ep','epa','goal_to_go',
        'half_seconds_remaining','touchdown','td_team','posteam','first_down']
p = pd.concat([pd.read_parquet(f'{D}/pbp{y}.parquet', columns=cols) for y in range(2018, SEASON + 1)])
p = p[(p.season_type == 'REG') & p.down.notna()].sort_values(['game_id', 'order_sequence'])
p['after'] = p.ep + p.epa
f = p[(p.down == 4) & (p.season < SEASON) & (p.half_seconds_remaining > 60) & p.after.notna()]
go, fg, pu = f[f.play_type.isin(['run', 'pass'])], f[f.play_type == 'field_goal'], f[f.play_type == 'punt']
go = go[go.goal_to_go == 0]; made = (go.first_down == 1) | ((go.touchdown == 1) & (go.td_team == go.posteam))
gg = f[f.play_type.isin(['run', 'pass']) & (f.goal_to_go == 1)]; gtd = (gg.touchdown == 1) & (gg.td_team == gg.posteam)
fail = pd.concat([go[~made], gg[~((gg.first_down == 1) | gtd)]])
X = lambda t: np.log(np.clip(np.asarray(t, float), 1, 20))[:, None]
conv = LogisticRegression(C=1e6).fit(X(go.ydstogo), made); goal = LogisticRegression(C=1e6).fit(X(gg.yardline_100), gtd)
win_v = np.polyfit((go.yardline_100 - go.ydstogo)[made], go.after[made], 3); lose_v = np.polyfit(fail.yardline_100, fail.after, 2)
def kick(z, n): return HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, max_iter=150, min_samples_leaf=n, monotonic_cst=[-1], random_state=0).fit(z[['yardline_100']].values, z.after)
kfg, kpu = kick(fg, 60), kick(pu, 100)
def go_minus_kick(t, y):
    t, y = np.asarray(t, float), np.asarray(y, float); at_goal = t >= y
    q = np.where(at_goal, goal.predict_proba(X(y))[:, 1], conv.predict_proba(X(t))[:, 1]); w = np.where(at_goal, 6.95, np.polyval(win_v, y - t))
    k = np.maximum(np.where(y <= 42, kfg.predict(y[:, None]), -9), np.where(y >= 33, kpu.predict(y[:, None]), -9))
    return q * w + (1 - q) * np.polyval(lose_v, y) - k
# what came next on the drive, skipping plays wiped out by a penalty
r = p[p.play_type != 'no_play'].copy(); g = r.groupby(['game_id', 'fixed_drive']); r['n_down'] = g.down.shift(-1); r['n_type'] = g.play_type.shift(-1)
s = pd.read_parquet(SNAPS).merge(r[['game_id', 'play_id', 'n_down', 'n_type']], on=['game_id', 'play_id'], how='left')
s = s[(s.down == 3) & s.ydstogo.between(3, 4) & (s.half_seconds_remaining > 60) & s.wp.between(0.05, 0.95) & ~s.qb_run & (s.season >= SEASON - 1)].copy()
s = s[go_minus_kick(s.ydstogo, s.yardline_100) > 0]
s['run'] = (s.isPass == 0).astype(int); s['failed'] = (s.n_down == 4).astype(int); s['went'] = s.failed * s.n_type.isin(['run', 'pass']).astype(int)
def roll(z): return {'snaps': len(z), 'runs': int(z.run.sum()), 'run_rate': z.run.mean(), 'failed': int(z.failed.sum()), 'went': int(z.went.sum()),
                     'went_rate': z.went.sum() / z.failed.sum() if z.failed.sum() else np.nan}
now = s[s.season == SEASON]; rows = []
for t in sorted(s.posteam.unique()):
    b = s[s.posteam == t]; rows.append({'posteam': t, **roll(now[now.posteam == t]), 'run_rate_two': b.run.mean(), 'snaps_two': len(b)})
d = pd.DataFrame(rows)
for c in ('run_rate', 'went_rate', 'run_rate_two'): d[c + '_rank'] = d[c].rank(ascending=False, method='min')
d = pd.concat([d, pd.DataFrame([{'posteam': 'NFL', **roll(now), 'run_rate_two': s.run.mean(), 'snaps_two': len(s)}])], ignore_index=True)
json.dump(json.loads(d.to_json(orient='records', double_precision=4)), open(f'{OUT}/two_down.json', 'w'), separators=(',', ':'))
print('two-down plan | league run rate', round(now.run.mean(), 3), '| went after a miss', round(now.went.sum() / now.failed.sum(), 3), '| DAL', d[d.posteam == 'DAL'].round(3).iloc[0].to_dict())
