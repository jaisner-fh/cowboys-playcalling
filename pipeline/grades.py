"""Weekly play-calling grades for every team-game of the current season, plus play-by-play detail."""
import sys, json, pandas as pd, numpy as np, warnings; warnings.filterwarnings('ignore')
from sklearn.ensemble import HistGradientBoostingClassifier
snaps = pd.read_parquet(sys.argv[1]); sc = pd.read_parquet(sys.argv[2]); fourth = pd.read_parquet(sys.argv[3]); OUT = sys.argv[4]
TEAM = 'DAL'; season = int(sc.season.max())
sc = sc.sort_values(['game_id','play_id']).copy()
# center call value on the league average call this season (moves the constant into 'situation'; snap EPA = situation + call value + execution)
_m = sc.call_value.mean(); sc['call_value'] -= _m; sc['x_sit'] += _m
# series success vs expected (model trained on prior seasons)
fs = snaps.sort_values(['game_id','play_id'])
first = fs[(fs.down == 1)].groupby(['game_id','series']).head(1)
first = first[first.series_success.notna()]
F = ['ydstogo','yardline_100','score_differential','half_seconds_remaining','game_seconds_remaining','wp','off_pass','off_rush','def_pass','def_rush','season']
m = HistGradientBoostingClassifier(max_depth=4, learning_rate=0.05, max_iter=400, min_samples_leaf=300, random_state=0).fit(first[first.season < season][F], first[first.season < season].series_success)
cur = first[first.season == season].copy(); cur['series_exp'] = m.predict_proba(cur[F])[:, 1]
# predictability: same-drive previous call; alternation = pass rate over expected after a pass minus after a run
sc['prev_pass'] = sc.groupby(['game_id','drive']).isPass.shift(1)
sc['resid_pass'] = sc.isPass - sc.xpass
sc['early'] = sc.down <= 2
neutral = sc.wp.between(0.2, 0.8) & (sc.half_seconds_remaining > 120)
def team_game(z):
    n = z[neutral.loc[z.index]]
    e = z[z.early & neutral.loc[z.index]]
    pa, pr = n[n.prev_pass == 1].resid_pass.mean(), n[n.prev_pass == 0].resid_pass.mean()
    return pd.Series({
        'plays': len(z), 'epa_per_play': z.epa.mean(), 'situation': z.x_sit.mean(), 'call_value': z.call_value.mean(),
        'call_value_total': z.call_value.sum(), 'call_cost': z.call_cost.mean(), 'execution': z.execution.mean(),
        'early_pass_rate': e.isPass.mean(), 'early_proe': e.resid_pass.mean() * 100,
        'first10_pass_rate': n[(n.down == 1) & (n.ydstogo == 10)].isPass.mean(),
        'alternation_gap': (pa - pr) * 100, 'matched_best': (z.call == z.best).mean()})
tg = sc.groupby(['season','week','game_id','posteam','defteam']).apply(team_game).reset_index()
ser = cur.groupby(['game_id','posteam']).agg(series=('series_success','size'), series_success=('series_success','mean'), series_exp=('series_exp','mean')).reset_index()
ser['series_above_exp'] = (ser.series_success - ser.series_exp) * 100
tg = tg.merge(ser, on=['game_id','posteam'], how='left')
f4 = fourth[fourth.season == season].groupby(['game_id','posteam']).agg(fourth_short_tries=('lost','size'), fourth_short_cost=('lost','sum')).reset_index()
tg = tg.merge(f4, on=['game_id','posteam'], how='left').fillna({'fourth_short_tries': 0, 'fourth_short_cost': 0})
for c, asc in (('call_value', False), ('execution', False), ('epa_per_play', False), ('series_above_exp', False), ('alternation_gap', True), ('fourth_short_cost', True)):
    tg[c + '_rank'] = tg.groupby('week')[c].rank(ascending=asc, method='min')
tg['teams_that_week'] = tg.groupby('week').posteam.transform('size')
tg.to_csv(f'{OUT}/team_games.csv', index=False)
# season to date per team
w = tg.copy()
st = w.groupby('posteam').apply(lambda z: pd.Series({
    'games': len(z), 'plays': z.plays.sum(),
    'epa_per_play': np.average(z.epa_per_play, weights=z.plays), 'situation': np.average(z.situation, weights=z.plays),
    'call_value': np.average(z.call_value, weights=z.plays), 'execution': np.average(z.execution, weights=z.plays),
    'call_value_total': z.call_value_total.sum(), 'series_above_exp': np.average(z.series_above_exp.fillna(0), weights=z.series.fillna(0) + 1e-9),
    'early_pass_rate': z.early_pass_rate.mean(), 'fourth_short_cost': z.fourth_short_cost.sum()})).reset_index()
alt = sc[neutral & sc.prev_pass.notna()].groupby('posteam').apply(lambda z: (z[z.prev_pass == 1].resid_pass.mean() - z[z.prev_pass == 0].resid_pass.mean()) * 100).rename('alternation_gap')
st = st.merge(alt.reset_index(), on='posteam')
for c, asc in (('call_value', False), ('execution', False), ('epa_per_play', False), ('series_above_exp', False), ('alternation_gap', True), ('fourth_short_cost', True), ('early_pass_rate', False)):
    st[c + '_rank'] = st[c].rank(ascending=asc, method='min').astype(int)
st.to_csv(f'{OUT}/season_to_date.csv', index=False)
# every team's snaps
d = sc.copy()
d['situation_text'] = d.apply(lambda r: f"{int(r.down)}{['st','nd','rd'][int(r.down)-1]} & {'Goal' if r.goal_to_go == 1 else int(r.ydstogo)} at {'own' if r.yardline_100 > 50 else 'opp'} {int(r.yardline_100 if r.yardline_100 <= 50 else 100 - r.yardline_100)}", axis=1)
keep = ['season','week','game_id','posteam','defteam','qtr','game_seconds_remaining','down','ydstogo','yardline_100','score_differential','situation_text','call','best','x_chosen','x_best','x_sit','call_value','call_cost','best_hist','backed','backed_cost','lead_mode','wp_cost','vegas_wp','epa','execution','desc']
d[keep].to_parquet(f'{OUT}/snaps_detail.parquet', index=False)
dw = tg[tg.posteam == TEAM].sort_values('week')
print('weeks graded', sorted(tg.week.unique())[-3:], '| team-games', len(tg))
print('\nDALLAS by game:'); print(dw[['week','defteam','plays','epa_per_play','situation','call_value','execution','call_value_rank','early_pass_rate','first10_pass_rate','alternation_gap','series_above_exp','fourth_short_cost']].round(3).to_string(index=False))
print('\nSEASON TO DATE, Dallas:'); print(st[st.posteam == TEAM].round(3).T.to_string())
print('\nleague call_value per play: best/worst 5'); print(st.sort_values('call_value', ascending=False)[['posteam','call_value','execution','epa_per_play','early_pass_rate']].round(3).head(5).to_string(index=False)); print(st.sort_values('call_value')[['posteam','call_value','execution','epa_per_play','early_pass_rate']].round(3).head(5).to_string(index=False))
print('corr(call_value, early_pass_rate) across teams', round(st.call_value.corr(st.early_pass_rate), 2))
