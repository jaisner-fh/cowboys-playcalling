"""Write the site's data files from the weekly grades.
Args: scored.parquet  grades_dir(grades.py output)  fourth.parquet  site_data_dir"""
import sys, os, json, datetime as dt, pandas as pd, numpy as np
SC, OUT, FOURTH, DATA = sys.argv[1:5]
TEAM = 'DAL'
os.makedirs(DATA, exist_ok=True)
LAB = {'run_uc': 'Run, under center', 'run_gun': 'Run, shotgun', 'pass_uc': 'Pass, under center', 'pass_gun': 'Pass, shotgun', 'sneak': 'QB sneak'}
def dump(name, rows):
    rows = json.loads(pd.DataFrame(rows).replace({np.nan: None}).to_json(orient='records', double_precision=4))
    json.dump(rows, open(f'{DATA}/{name}.json', 'w'), separators=(',', ':'))
def score_text(s):
    s = int(s); return f'Up {s}' if s > 0 else (f'Down {-s}' if s < 0 else 'Tied')
tg = pd.read_csv(f'{OUT}/team_games.csv'); st = pd.read_csv(f'{OUT}/season_to_date.csv'); ds = pd.read_csv(f'{OUT}/dallas_snaps.csv')
# season to date, every team
dump('season', st)
# Dallas game by game
dw = tg[tg.posteam == TEAM].sort_values('week').copy()
dw['game'] = 'W' + dw.week.astype(str) + ' ' + dw.defteam
dump('dallas_weeks', dw[['week','game','defteam','plays','epa_per_play','situation','call_value','call_value_total','execution','early_pass_rate',
                         'first10_pass_rate','alternation_gap','series_above_exp','fourth_short_tries','fourth_short_cost','matched_best',
                         'call_value_rank','execution_rank','epa_per_play_rank','series_above_exp_rank','alternation_gap_rank','teams_that_week']])
# the down-to-down pattern, neutral situations
sc = pd.read_parquet(SC).sort_values(['game_id','play_id'])
sc['call_value'] -= sc.call_value.mean()
neutral = sc.wp.between(0.2, 0.8) & (sc.half_seconds_remaining > 120)
sc['prev_pass'] = sc.groupby(['game_id','drive']).isPass.shift(1); sc['prev_down'] = sc.groupby(['game_id','drive']).down.shift(1)
def pat(z):
    return [z[(z.down == 1) & (z.ydstogo == 10)].isPass.mean(),
            z[(z.down == 2) & (z.prev_down == 1) & (z.prev_pass == 0)].isPass.mean(),
            z[(z.down == 2) & (z.prev_down == 1) & (z.prev_pass == 1)].isPass.mean()]
n = sc[neutral]; d_, l_ = pat(n[n.posteam == TEAM]), pat(n)
labels = ['Pass rate on 1st and 10', 'Pass rate on 2nd down after a 1st-down run', 'Pass rate on 2nd down after a 1st-down pass']
dump('pattern', [{'measure': m, 'dallas': a, 'league': b} for m, a, b in zip(labels, d_, l_)])
# call value by down and run/pass
sc['kind'] = np.where(sc.isPass == 1, 'Pass', 'Run')
rows = []
for (dn, k), z in sc[sc.down <= 3].groupby(['down','kind']):
    dz = z[z.posteam == TEAM]
    rows.append({'slot': f"{['1st','2nd','3rd'][int(dn)-1]} down {k.lower()}", 'down': int(dn), 'kind': k, 'dallas_plays': len(dz),
                 'dallas_call_value': dz.call_value.mean(), 'league_call_value': z.call_value.mean()})
dump('by_down', rows)
# every Dallas snap, slimmed
ds['half_secs'] = np.where(ds.qtr <= 2, ds.game_seconds_remaining - 1800, ds.game_seconds_remaining)
ds['call_label'] = ds.call.map(LAB); ds['best_label'] = ds.best.map(LAB); ds['score'] = ds.score_differential.map(score_text)
ds['play'] = ds.desc.str.slice(0, 160)
ds['late'] = ds.half_secs < 60          # last minute of a half: left out of "costliest" lists
dump('dallas_snaps', ds[['week','defteam','qtr','down','situation_text','score','call_label','best_label','call_value','call_cost','epa','late','play']])
# costliest calls of the season
c = ds[~ds.late].sort_values('call_cost', ascending=False).head(15).copy(); c['rank'] = range(1, len(c) + 1)
dump('costly_calls', c[['rank','week','defteam','qtr','situation_text','score','call_label','best_label','call_cost','epa','play']])
# Dallas 4th and short decisions
f = pd.read_parquet(FOURTH); f = f[(f.posteam == TEAM) & (f.season == f.season.max())].sort_values(['week','game_seconds_remaining'], ascending=[True, False]).copy()
f['situation_text'] = f.apply(lambda r: f"4th & {int(r.ydstogo)} at {'own' if r.yardline_100 > 50 else 'opp'} {int(r.yardline_100 if r.yardline_100 <= 50 else 100 - r.yardline_100)}", axis=1)
f['score'] = f.score_differential.map(score_text)
f['call_label'] = f.call5.map(LAB); f['best_label'] = f.best.map(LAB)
dump('dallas_fourth', f[['week','defteam','qtr','situation_text','score','call_label','best_label','conv','lost']])
latest = dw.iloc[-1]
json.dump({'built': dt.datetime.now(dt.timezone.utc).isoformat(timespec='minutes'), 'season': int(tg.season.max()),
           'league_through_week': int(tg.week.max()), 'latest_week': int(latest.week), 'latest_game': latest.game},
          open(f'{DATA}/meta.json', 'w'))
print('site data written | league through week', int(tg.week.max()), '| latest Dallas game', latest.game)
