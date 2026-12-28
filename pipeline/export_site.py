"""Write the site's data files from the weekly grades.
Args: scored.parquet  grades_dir(grades.py output)  fourth.parquet  site_data_dir  decisions.parquet  data_dir
League-wide numbers go in season.json and meta.json. Everything about one team goes in teams/<TEAM>.json; defense.py adds its part to the same file."""
import sys, os, json, datetime as dt, pandas as pd, numpy as np
SC, OUT, FOURTH, DATA, DEC, RAW = sys.argv[1:7]
os.makedirs(f'{DATA}/teams', exist_ok=True)
LAB = {'run_uc': 'Run, under center', 'run_gun': 'Run, shotgun', 'pass_uc': 'Pass, under center', 'pass_gun': 'Pass, shotgun', 'sneak': 'QB sneak'}
def clean(rows): return json.loads(pd.DataFrame(rows).replace({np.nan: None}).to_json(orient='records', double_precision=4))
def dump(name, rows): json.dump(clean(rows), open(f'{DATA}/{name}.json', 'w'), separators=(',', ':'))
B = {}                                                    # team -> {file name: rows}
def put(team, name, rows): B.setdefault(team, {})[name] = clean(rows)
def score_text(s):
    s = int(s); return f'Up {s}' if s > 0 else (f'Down {-s}' if s < 0 else 'Tied')
tg = pd.read_csv(f'{OUT}/team_games.csv'); st = pd.read_csv(f'{OUT}/season_to_date.csv'); snaps = pd.read_parquet(f'{OUT}/snaps_detail.parquet')
TEAMS = sorted(st.posteam)
# go / kick / punt decisions
dec = pd.read_parquet(DEC)
live = dec[~dec.decided]
dteam = live.groupby('posteam').agg(decisions=('cost', 'size'), decision_cost=('cost', 'sum'), decision_misses=('cost', lambda c: int((c >= 1).sum()))).reset_index()
dteam['decision_cost_rank'] = dteam.decision_cost.rank(method='min').astype(int)
dgame = live.groupby(['posteam', 'week']).agg(decision_cost=('cost', 'sum'), decision_misses=('cost', lambda c: int((c >= 1).sum()))).reset_index()
st = st.merge(dteam, on='posteam', how='left')
tg = tg.merge(dgame, on=['posteam', 'week'], how='left')
tg[['decision_cost', 'decision_misses']] = tg[['decision_cost', 'decision_misses']].fillna(0)
# first down: pass rate vs expected (nflverse xpass; scrambles count as pass calls), results, and call value by down
s1 = pd.read_parquet(SC)
s1['call_value'] -= s1.call_value.mean()
def fd_stats(z):
    f = z[(z.down == 1) & z.xpass.notna()]; r = f[f.isPass == 0]; pz = f[f.isPass == 1]
    return pd.Series({'fd_plays': len(f), 'fd_pass_rate': f.isPass.mean(), 'fd_xpass': f.xpass.mean(),
                      'fd_proe': 100 * (f.isPass.mean() - f.xpass.mean()) if len(f) else np.nan,
                      'fd_runs': len(r), 'fd_run_yds': r.yards_gained.sum(), 'fd_run_epa': r.epa.mean(),
                      'fd_passes': len(pz), 'fd_pass_yds': pz.yards_gained.sum(), 'fd_pass_epa': pz.epa.mean(),
                      'cv_first': z[z.down == 1].call_value.mean(), 'cv_later': z[z.down.isin([2, 3])].call_value.mean()})
fg_ = s1.groupby(['posteam', 'week']).apply(fd_stats, include_groups=False).reset_index()
fg_['fd_proe_rank'] = fg_.groupby('week').fd_proe.rank(method='min').astype(int)          # 1 = most run-heavy that week
fg_['cv_first_rank'] = fg_.groupby('week').cv_first.rank(ascending=False, method='min').astype(int)
fg_['cv_later_rank'] = fg_.groupby('week').cv_later.rank(ascending=False, method='min').astype(int)
fs_ = s1.groupby('posteam').apply(fd_stats, include_groups=False).reset_index()
fs_['fd_proe_rank'] = fs_.fd_proe.rank(method='min').astype(int)
fs_['cv_first_rank'] = fs_.cv_first.rank(ascending=False, method='min').astype(int)
fs_['cv_later_rank'] = fs_.cv_later.rank(ascending=False, method='min').astype(int)
tg = tg.merge(fg_, on=['posteam', 'week'], how='left')
st = st.merge(fs_, on='posteam', how='left')
# season to date, every team
dump('season', st)
# game by game
WK = ['week','game','defteam','plays','epa_per_play','situation','call_value','call_value_total','execution','early_pass_rate',
                         'first10_pass_rate','alternation_gap','series_above_exp','fourth_short_tries','fourth_short_cost','matched_best',
                         'call_value_rank','execution_rank','epa_per_play_rank','series_above_exp_rank','alternation_gap_rank','teams_that_week','decision_cost','decision_misses',
                         'fd_plays','fd_pass_rate','fd_xpass','fd_proe','fd_runs','fd_run_yds','fd_run_epa','fd_passes','fd_pass_yds','fd_pass_epa',
                         'cv_first','cv_later','fd_proe_rank','cv_first_rank','cv_later_rank']
for T in TEAMS:
    dw = tg[tg.posteam == T].sort_values('week').copy(); dw['game'] = 'W' + dw.week.astype(str) + ' ' + dw.defteam
    put(T, 'team_weeks', dw[WK])
# the down-to-down pattern, neutral situations
sc = pd.read_parquet(SC).sort_values(['game_id','play_id'])
sc['call_value'] -= sc.call_value.mean()
neutral = sc.wp.between(0.2, 0.8) & (sc.half_seconds_remaining > 120)
sc['prev_pass'] = sc.groupby(['game_id','drive']).isPass.shift(1); sc['prev_down'] = sc.groupby(['game_id','drive']).down.shift(1)
def pat(z):
    return [z[(z.down == 1) & (z.ydstogo == 10)].isPass.mean(),
            z[(z.down == 2) & (z.prev_down == 1) & (z.prev_pass == 0)].isPass.mean(),
            z[(z.down == 2) & (z.prev_down == 1) & (z.prev_pass == 1)].isPass.mean()]
n = sc[neutral]; l_ = pat(n)
labels = ['Pass rate on 1st and 10', 'Pass rate on 2nd down after a 1st-down run', 'Pass rate on 2nd down after a 1st-down pass']
for T in TEAMS: put(T, 'pattern', [{'measure': m, 'team': a, 'league': b} for m, a, b in zip(labels, pat(n[n.posteam == T]), l_)])
# call value by down and run/pass
sc['kind'] = np.where(sc.isPass == 1, 'Pass', 'Run')
rows = {T: [] for T in TEAMS}
for (dn, k), z in sc[sc.down <= 3].groupby(['down','kind']):
  for T in TEAMS:
    dz = z[z.posteam == T]
    rows[T].append({'slot': f"{['1st','2nd','3rd'][int(dn)-1]} down {k.lower()}", 'down': int(dn), 'kind': k, 'team_plays': len(dz),
                 'team_call_value': dz.call_value.mean(), 'league_call_value': z.call_value.mean()})
for T in TEAMS: put(T, 'by_down', rows[T])
# costliest calls: five per game, and the season's worst fifteen
ds = snaps
ds['half_secs'] = np.where(ds.qtr <= 2, ds.game_seconds_remaining - 1800, ds.game_seconds_remaining)
ds['call_label'] = ds.call.map(LAB); ds['best_label'] = ds.best.map(LAB); ds['backed_label'] = ds.backed.map(LAB); ds['score'] = ds.score_differential.map(score_text)
ds['play'] = ds.desc.str.slice(0, 160)
ds['late'] = ds.half_secs < 60          # last minute of a half: left out of "costliest" lists
# ranked against the best call with real history behind it (backed_cost); leaps to a call teams rarely make there are listed on their own
MIN_HIST = 100
GC = ['week','defteam','qtr','down','situation_text','score','call_label','best_label','call_value','call_cost','best_hist','backed_label','backed_cost','lead_mode','wp_cost','epa','late','play']
CC = ['rank','week','defteam','qtr','situation_text','score','call_label','best_label','call_cost','best_hist','backed_label','backed_cost','lead_mode','wp_cost','epa','play']
for T, z in ds[~ds.late].groupby('posteam'):
    z = z.sort_values('backed_cost', ascending=False)
    put(T, 'game_calls', z.groupby('week').head(5)[GC])
    z = z[z.vegas_wp.between(0.05, 0.95)]          # season lists: only games still in doubt
    c = z.head(15).copy(); c['rank'] = range(1, len(c) + 1)
    put(T, 'costly_calls', c[CC])
    t = z[~z.lead_mode].sort_values('call_cost', ascending=False).head(15); t = t[t.best_hist < MIN_HIST].copy(); t['rank'] = range(1, len(t) + 1)
    put(T, 'thin_calls', t[CC])
# 4th and short decisions
f = pd.read_parquet(FOURTH); f = f[f.season == f.season.max()].sort_values(['week','game_seconds_remaining'], ascending=[True, False]).copy()
f['situation_text'] = f.apply(lambda r: f"4th & {int(r.ydstogo)} at {'own' if r.yardline_100 > 50 else 'opp'} {int(r.yardline_100 if r.yardline_100 <= 50 else 100 - r.yardline_100)}", axis=1)
f['score'] = f.score_differential.map(score_text)
f['call_label'] = f.call5.map(LAB); f['best_label'] = f.best.map(LAB)
for T in TEAMS: put(T, 'team_fourth', f[f.posteam == T][['week','defteam','qtr','situation_text','score','call_label','best_label','conv','lost']])
# every 4th down: go, kick or punt
dd = dec.sort_values(['week', 'game_seconds_remaining'], ascending=[True, False]).copy()
def spot(yl):
    yl = int(yl); return 'midfield' if yl == 50 else (f'own {100 - yl}' if yl > 50 else f'opp {yl}')
dd['situation_text'] = [f"4th & {'goal' if g == 1 else int(t)} at {spot(y)}" for g, t, y in zip(dd.goal_to_go, dd.ydstogo, dd.yardline_100)]
dd['score'] = dd.score_differential.map(score_text)
dd['verdict'] = np.where(dd.decided, 'Game decided', np.where(dd.choice == dd.best, 'Agree', np.where(dd.cost < 1, 'Toss-up', 'Against')))
dd['play'] = dd.desc.str.slice(0, 140)
for T in TEAMS: put(T, 'team_decisions', dd[dd.posteam == T][['week','defteam','qtr','time','situation_text','score','choice','best','p_convert','p_fg','wp_go','wp_kick','wp_punt','cost','margin','verdict','play']])
# run game by down: designed runs (no scrambles or kneels), regular season, this season and since the start of last season
season_now = int(tg.season.max())
pcols = ['season','season_type','posteam','down','yardline_100','play_type','qb_scramble','qb_kneel','epa','success']
raw = pd.concat([pd.read_parquet(f'{RAW}/pbp{y}.parquet', columns=pcols) for y in (season_now - 1, season_now)], ignore_index=True)
raw = raw[(raw.season_type == 'REG') & raw.down.isin([1, 2, 3]) & raw.epa.notna() & raw.play_type.isin(['run', 'pass']) & (raw.qb_kneel != 1)]
raw['run'] = (raw.play_type == 'run') & (raw.qb_scramble != 1)
slots = [('1st down', lambda z: z.down == 1), ('2nd down', lambda z: z.down == 2), ('3rd down', lambda z: z.down == 3),
         ('1st down, red zone', lambda z: (z.down == 1) & (z.yardline_100 <= 20)), ('1st down, outside the red zone', lambda z: (z.down == 1) & (z.yardline_100 > 20))]
rows = {T: [] for T in TEAMS}
for span, z0 in [('season', raw[raw.season == season_now]), ('two', raw)]:
    for order, (slot, cond) in enumerate(slots):
        z = z0[cond(z0)]; r = z[z.run]; ps = z[~z.run]
        t = r.groupby('posteam').agg(n=('epa', 'size'), epa=('epa', 'mean'), sr=('success', 'mean'))
        t['epa_rank'] = t.epa.rank(ascending=False, method='min'); t['n_rank'] = t.n.rank(ascending=False, method='min')
        t['share'] = r.groupby('posteam').size() / z.groupby('posteam').size()
        t['share_rank'] = t.share.rank(ascending=False, method='min')
        lg_pass = ps.epa.mean(); tp = ps.groupby('posteam').epa.mean()
        for T in t.index.intersection(TEAMS):
          d = t.loc[T]
          rows[T].append({'span': span, 'order': order, 'slot': slot, 'team_runs': int(d.n), 'team_runs_rank': int(d.n_rank), 'team_run_share': d.share,
                     'team_run_share_rank': int(d.share_rank), 'team_rush_epa': d.epa, 'team_rush_epa_rank': int(d.epa_rank), 'team_rush_sr': d.sr,
                     'lg_rush_epa': r.epa.mean(), 'lg_rush_sr': r.success.mean(), 'lg_run_share': len(r) / len(z),
                     'team_pass_epa': tp.get(T, np.nan), 'lg_pass_epa': lg_pass})
for T in TEAMS: put(T, 'run_by_down', rows[T])
for T in TEAMS: json.dump(B[T], open(f'{DATA}/teams/{T}.json', 'w'), separators=(',', ':'))
# files from the Dallas-only version of the site
for old in ('dallas_weeks', 'dallas_snaps', 'dallas_fourth', 'dallas_decisions', 'pattern', 'by_down', 'costly_calls', 'run_by_down', 'def_weeks', 'def_callers', 'def_tend', 'def_rush', 'def_plays', 'def_meta'):
    if os.path.exists(f'{DATA}/{old}.json'): os.remove(f'{DATA}/{old}.json')
json.dump({'built': dt.datetime.now(dt.timezone.utc).isoformat(timespec='minutes'), 'season': int(tg.season.max()),
           'league_through_week': int(tg.week.max())},
          open(f'{DATA}/meta.json', 'w'))
print('site data written | league through week', int(tg.week.max()), '| teams', len(TEAMS))
