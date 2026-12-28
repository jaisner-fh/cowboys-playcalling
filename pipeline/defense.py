"""Defensive report card: what each defense allowed vs what an average defense would allow in the same spots
against the same offenses, plus blitz / rush / box tendencies.
There is no call-value number on purpose. Tested out of sample (train 2022-24, score 2025-26), models of the
blitz, rush and box choice predicted results slightly worse than ignoring the choice.
Sign: EPA ALLOWED everywhere, so lower (more negative) is better for the defense.
Args: snaps.parquet  data_dir  site_data_dir  [test]"""
import sys, os, json, pandas as pd, numpy as np, warnings; warnings.filterwarnings('ignore')
from sklearn.ensemble import HistGradientBoostingRegressor as HR, HistGradientBoostingClassifier as HC
SNAPS, RAW, OUT = sys.argv[1:4]; TEST = len(sys.argv) > 4 and sys.argv[4] == 'test'
# defensive play-callers by team and season: (name, first week, last week), from callers.py
CALLERS = {}
_c = pd.read_csv(f'{RAW}/callers.csv').sort_values(['team', 'season', 'week'])
for (t_, s_), z_ in _c[_c.week <= 18].groupby(['team', 'season']):
    runs = []
    for w_, n_ in zip(z_.week, z_.def_play_caller):
        if runs and runs[-1][0] == n_: runs[-1][2] = w_
        else: runs.append([n_, w_, w_])
    CALLERS.setdefault(t_, {})[int(s_)] = [tuple(r) for r in runs]
a = pd.read_parquet(SNAPS); a = a[a.down <= 3].copy()
season = int(a.season.max()); prev = season - 1
a['play_id'] = a.play_id.astype(float); a['ytg'] = a.ydstogo.clip(1, 20)
# ---- turnovers from play-by-play, charting from FTN
to = pd.concat([pd.read_parquet(f'{RAW}/pbp{y}.parquet', columns=['game_id', 'play_id', 'interception', 'fumble_lost']) for y in (prev, season)])
to['play_id'] = to.play_id.astype(float)
a = a.merge(to, on=['game_id', 'play_id'], how='left')
a['turnover'] = ((a.interception == 1) | (a.fumble_lost == 1)).astype(int)
f = pd.concat([pd.read_parquet(f'{RAW}/ftn{y}.parquet') for y in range(2022, season + 1)])
f = f.rename(columns={'nflverse_game_id': 'game_id', 'nflverse_play_id': 'play_id'})[['game_id', 'play_id', 'n_offense_backfield', 'n_defense_box', 'n_blitzers', 'n_pass_rushers']]
f['play_id'] = f.play_id.astype(float); f = f.drop_duplicates(['game_id', 'play_id'])
a = a.merge(f, on=['game_id', 'play_id'], how='left')
a['box'] = a.n_defense_box.where(a.n_defense_box.between(2, 11))
a['rushers'] = a.n_pass_rushers.where(a.n_pass_rushers.between(2, 9) & (a.isPass == 1))
a['blitz'] = np.where(a.rushers.notna(), (a.n_blitzers > 0).astype(float), np.nan)
# ---- expected EPA for an average defense: the spot and the OFFENSE's recent form (the defense's own form is left out,
#      otherwise a bad defense would be 'expected' to be bad)
BASE = ['down', 'ytg', 'yardline_100', 'goal_to_go', 'score_differential', 'half_seconds_remaining', 'game_seconds_remaining', 'wp',
        'posteam_timeouts_remaining', 'defteam_timeouts_remaining', 'off_pass', 'off_rush']
def reg(): return HR(max_depth=5, learning_rate=.05, max_iter=600, min_samples_leaf=400, early_stopping=True, validation_fraction=.15, n_iter_no_change=30, random_state=0)
if TEST:
    tr, te = a[a.season <= 2024], a[a.season >= 2025].copy()
    te['x'] = reg().fit(tr[BASE].astype(float), tr.epa).predict(te[BASE].astype(float))
    print('MSE mean', round(((te.epa - tr.epa.mean()) ** 2).mean(), 4), 'model', round(((te.epa - te.x) ** 2).mean(), 4))
    print(te.groupby(pd.qcut(te.x, 5)).agg(p=('x', 'mean'), a=('epa', 'mean')).round(3))
    te['r'] = te.epa - te.x; k = ['season', 'defteam']
    for c in ('epa', 'r'):
        o, e = te[te.week % 2 == 1].groupby(k)[c].mean(), te[te.week % 2 == 0].groupby(k)[c].mean()
        print('odd-even week reliability', c, round(o.corr(e), 2))
    sys.exit()
tr = a[a.season < season]; cur = a[a.season >= prev].copy()
cur['x'] = reg().fit(tr[BASE].astype(float), tr.epa).predict(cur[BASE].astype(float))
P = BASE + ['isPass']; cur['xk'] = reg().fit(tr[P].astype(float), tr.epa).predict(cur[P].astype(float))
cur['x'] += cur.groupby('season').epa.transform('mean') - cur.groupby('season').x.transform('mean')          # league average = 0 each season
g_ = cur.groupby(['season', 'isPass']); cur['xk'] += g_.epa.transform('mean') - g_.xk.transform('mean')
cur['vs'] = cur.epa - cur.x; cur['vsk'] = cur.epa - cur.xk
BL = [c for c in BASE if 'timeouts' not in c] + ['shotgun', 'n_offense_backfield']
bt = tr[tr.blitz.notna()]; m = HC(max_depth=4, learning_rate=.05, max_iter=150, min_samples_leaf=300, random_state=0).fit(bt[BL].astype(float), bt.blitz)
cur['xb'] = np.where(cur.blitz.notna(), m.predict_proba(cur[BL].astype(float))[:, 1], np.nan)
cur['xb'] += cur.groupby('season').blitz.transform('mean') - cur.groupby('season').xb.transform('mean')
cur['big'] = (((cur.isPass == 1) & (cur.yards_gained >= 20)) | ((cur.isPass == 0) & (cur.yards_gained >= 10))).astype(float)
# sets of downs allowed vs expected
S = ['ydstogo', 'yardline_100', 'score_differential', 'half_seconds_remaining', 'game_seconds_remaining', 'wp', 'off_pass', 'off_rush']
fi = a.sort_values(['game_id', 'play_id']); fi = fi[fi.down == 1].groupby(['game_id', 'series']).head(1); fi = fi[fi.series_success.notna()]
sm = HC(max_depth=4, learning_rate=.05, max_iter=400, min_samples_leaf=300, random_state=0).fit(fi[fi.season < season][S], fi[fi.season < season].series_success)
fc = fi[fi.season >= prev].copy(); fc['sx'] = sm.predict_proba(fc[S])[:, 1]; fc['sx'] += fc.groupby('season').series_success.transform('mean') - fc.groupby('season').sx.transform('mean')
def stats(z, ser):
    p, r, b, n = z[z.isPass == 1], z[z.isPass == 0], z[z.blitz == 1], z[z.blitz == 0]
    return pd.Series({'plays': len(z), 'epa': z.epa.mean(), 'expected': z.x.mean(), 'vs_exp': z.vs.mean(), 'total': z.vs.sum(),
        'pass_vs': p.vsk.mean(), 'run_vs': r.vsk.mean(), 'pass_epa': p.epa.mean(), 'run_epa': r.epa.mean(), 'passes': len(p), 'runs': len(r),
        'success': z.success.mean(), 'big_rate': z.big.mean(), 'bigs': z.big.sum(), 'takeaways': z.turnover.sum(), 'vs_no_to': z[z.turnover == 0].vs.mean(),
        'sacks': z.sack.sum(), 'series_vs': 100 * (ser.series_success - ser.sx).mean(),
        'charted': z.blitz.notna().sum(), 'blitz': z.blitz.mean(), 'blitz_exp': z.xb.mean(), 'blitz_oe': 100 * (z.blitz - z.xb).mean(),
        'blitz_epa': b.epa.mean(), 'noblitz_epa': n.epa.mean(), 'blitzes': len(b), 'box': z.box.mean()})
RK = {'epa': 1, 'vs_exp': 1, 'pass_vs': 1, 'run_vs': 1, 'success': 1, 'big_rate': 1, 'vs_no_to': 1, 'series_vs': 1, 'blitz_epa': 1, 'noblitz_epa': 1,
      'blitz': 0, 'blitz_oe': 0, 'box': 0, 'takeaways': 0}
def ranks(t, by=None):
    for c, asc in RK.items():
        t[c + '_rank'] = (t.groupby(by)[c] if by else t[c]).rank(ascending=bool(asc), method='min')
    return t
now, sn = cur[cur.season == season], fc[fc.season == season]
seas = ranks(pd.DataFrame([dict(team=t, **stats(z, sn[sn.defteam == t])) for t, z in now.groupby('defteam')]))
wk = ranks(pd.DataFrame([dict(week=int(w), team=t, opp=z.posteam.iloc[0], home=int(z.home_team.iloc[0] == t), **stats(z, sn[(sn.defteam == t) & (sn.week == w)])) for (w, t), z in now.groupby(['week', 'defteam'])]), 'week')
wk['teams'] = wk.groupby('week').team.transform('size')
def clean(df): return json.loads(pd.DataFrame(df).replace({np.nan: None}).to_json(orient='records', double_precision=4))
json.dump(clean(seas), open(f'{OUT}/def_season.json', 'w'), separators=(',', ':'))
def build(TEAM):
  MINE = CALLERS.get(TEAM, {})
  who = lambda s, w: next((n for n, lo, hi in MINE.get(s, []) if lo <= w <= hi), None)
  dw = wk[wk.team == TEAM].sort_values('week').copy(); dw['caller'] = [who(season, w) for w in dw.week]; dw['game'] = 'W' + dw.week.astype(str) + ' ' + dw.opp
  # ---- play-callers: interval from resampling whole games
  rng = np.random.default_rng(0); rows = []; games = {}
  for s in (prev, season):
      lgt = cur[cur.season == s].groupby('defteam').vs.mean()
      for n, lo, hi in MINE.get(s, []):
          z = cur[(cur.season == s) & (cur.defteam == TEAM) & cur.week.between(lo, hi)]
          if z.empty: continue
          gg = z.groupby('game_id').vs.agg(['sum', 'count']).values; games[s, n] = gg
          ix = rng.integers(0, len(gg), (4000, len(gg))); bs = gg[ix, 0].sum(1) / gg[ix, 1].sum(1)
          q = fc[(fc.season == s) & (fc.defteam == TEAM) & fc.week.between(lo, hi)]
          rows.append(dict(caller=n, season=s, first_week=int(z.week.min()), last_week=int(z.week.max()), games=len(gg), lo=np.percentile(bs, 5), hi=np.percentile(bs, 95),
                           would_rank=int((lgt.drop(TEAM) < z.vs.mean()).sum() + 1), **stats(z, q)))
  callers = pd.DataFrame(rows); change = None
  if len(MINE.get(season, [])) == 2 and all((season, n) in games for n, _, _ in MINE[season]):
      A, B = (games[season, n] for n, _, _ in MINE[season]); d = []
      for _ in range(4000):
          x, y = A[rng.integers(0, len(A), len(A))], B[rng.integers(0, len(B), len(B))]; d.append(y[:, 0].sum() / y[:, 1].sum() - x[:, 0].sum() / x[:, 1].sum())
      change = dict(old=MINE[season][0][0], new=MINE[season][1][0], diff=B[:, 0].sum() / B[:, 1].sum() - A[:, 0].sum() / A[:, 1].sum(), lo=np.percentile(d, 5), hi=np.percentile(d, 95))
  # ---- tendencies by situation
  SIT = [('1st down', lambda z: z.down == 1), ('2nd & 6 or less', lambda z: (z.down == 2) & (z.ydstogo <= 6)), ('2nd & 7+', lambda z: (z.down == 2) & (z.ydstogo > 6)),
         ('3rd & 1-3', lambda z: (z.down == 3) & (z.ydstogo <= 3)), ('3rd & 4-6', lambda z: (z.down == 3) & z.ydstogo.between(4, 6)), ('3rd & 7+', lambda z: (z.down == 3) & (z.ydstogo > 6)),
         ('Red zone', lambda z: z.yardline_100 <= 20)]
  spans = [('season', now)] + [(n, now[now.week.between(lo, hi)]) for n, lo, hi in MINE.get(season, []) if len(now[(now.defteam == TEAM) & now.week.between(lo, hi)])]
  tend = []
  for sp, z0 in spans:
      for o, (lab, c) in enumerate(SIT):
          z = z0[c(z0)]; d = z[z.defteam == TEAM]
          tend.append(dict(span=sp, order=o, slot=lab, plays=len(d), drop=int(d.blitz.notna().sum()), blitz=d.blitz.mean(), lg_blitz=z.blitz.mean(), box=d.box.mean(), lg_box=z.box.mean(), vs_exp=d.vs.mean(),
                           rank=z.groupby('defteam').vs.mean().rank(method='min').get(TEAM), blitz_rank=z.groupby('defteam').blitz.mean().rank(ascending=False, method='min').get(TEAM)))
  # ---- results by number of rushers
  RT = [('3 or fewer', lambda z: z.rushers <= 3), ('4', lambda z: z.rushers == 4), ('5', lambda z: z.rushers == 5), ('6 or more', lambda z: z.rushers >= 6)]
  c0 = now[now.blitz.notna()]; cd = c0[c0.defteam == TEAM]; rush = []
  for o, (lab, c) in enumerate(RT):
      d, l = cd[c(cd)], c0[c(c0)]
      rush.append(dict(order=o, slot=lab, n=len(d), share=len(d) / max(1, len(cd)), lg_share=len(l) / len(c0), epa=d.epa.mean(), lg_epa=l.epa.mean(), success=d.success.mean(), lg_success=l.success.mean()))
  # ---- costliest snaps
  d = now[now.defteam == TEAM].copy()
  yl = d.yardline_100.astype(int)
  d['situation'] = [f"{int(x)}{['st','nd','rd'][int(x)-1]} & {'Goal' if g == 1 else int(t)} at {'midfield' if y == 50 else ('own ' + str(100 - y) if y > 50 else 'opp ' + str(y))}" for x, g, t, y in zip(d.down, d.goal_to_go, d.ydstogo, yl)]
  sd = -d.score_differential.astype(int); d['score'] = ['Tied' if s == 0 else (f'Up {s}' if s > 0 else f'Down {-s}') for s in sd]
  d['look'] = [('' if pd.isna(b) else f'{int(b)} in box') + ('' if pd.isna(r) else f', {int(r)} rushed' + (' (blitz)' if bl == 1 else '')) for b, r, bl in zip(d.box, d.rushers, d.blitz)]
  d['play'] = d.desc.str.slice(0, 160)
  plays = d.sort_values('epa', ascending=False)
  plays = pd.concat([plays.groupby('week').head(5), plays.sort_values('epa').groupby('week').head(3)])
  dal_c = dw[dw.charted > 0]
  p = f'{OUT}/teams/{TEAM}.json'; b = json.load(open(p)) if os.path.exists(p) else {}
  b.update(def_weeks=clean(dw), def_callers=clean(callers), def_tend=clean(tend), def_rush=clean(rush),
           def_plays=clean(plays[['week', 'posteam', 'qtr', 'situation', 'score', 'look', 'epa', 'yards_gained', 'play']]),
           def_meta={'season': season, 'change': change and {k: (round(float(v), 4) if isinstance(v, float) else v) for k, v in change.items()}, 'charted_week': int(dal_c.week.max()) if len(dal_c) else None})
  json.dump(b, open(p, 'w'), separators=(',', ':'))
os.makedirs(f'{OUT}/teams', exist_ok=True)
for t in sorted(seas.team): build(t)
print('defense graded for', len(seas), 'teams | best', seas.sort_values('vs_exp').team.head(3).tolist(), '| worst', seas.sort_values('vs_exp').team.tail(3).tolist())
