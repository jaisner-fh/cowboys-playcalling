"""Every 1st-3rd down run/pass snap 2018-2026 with situation, call type and team strength to date."""
import sys, pandas as pd, numpy as np
D = sys.argv[1]; D26 = sys.argv[2]; OUT = sys.argv[3]
cols = ['game_id','play_id','season','season_type','week','game_date','posteam','defteam','home_team','down','ydstogo','yardline_100','goal_to_go',
        'qtr','game_seconds_remaining','half_seconds_remaining','score_differential','wp','posteam_timeouts_remaining','defteam_timeouts_remaining',
        'play_type','pass','rush','qb_scramble','sack','shotgun','no_huddle','epa','vegas_wp','vegas_wpa','success','series','series_success','drive','first_down','touchdown','td_team',
        'two_point_attempt','rusher_player_id','passer_player_id','desc','xpass','yards_gained','air_yards','fourth_down_converted','fourth_down_failed']
fr = []
for y in range(2018, 2027):
    path = f'{D26}/pbp2026.parquet' if y == 2026 else f'{D}/pbp{y}.parquet'
    p = pd.read_parquet(path, columns=cols); p = p[p.season_type == 'REG']
    qbs = p.loc[p.passer_player_id.notna(), ['game_id','posteam','passer_player_id']].drop_duplicates()
    qbs = set(zip(qbs.game_id, qbs.posteam, qbs.passer_player_id))
    s = p[p.play_type.isin(['run','pass']) & p.down.notna() & (p.two_point_attempt != 1) & p.epa.notna()].copy()
    s['qb_run'] = [((g, t, r) in qbs) and sc == 0 and ru == 1 for g, t, r, sc, ru in zip(s.game_id, s.posteam, s.rusher_player_id, s.qb_scramble, s.rush)]
    fr.append(s)
a = pd.concat(fr, ignore_index=True)
a['isPass'] = (a['pass'] == 1).astype(int)
form = np.where(a.shotgun == 1, 'gun', 'uc')
a['call'] = np.where((a.qb_run) & (a.shotgun == 0) & (a.ydstogo <= 2), 'sneak', np.where(a.isPass == 1, 'pass_', 'run_') + form)
# team strength to date: previous 10 games (any season), offense pass/rush EPA per play and defense allowed, shrunk to league mean
g = a.groupby(['game_id','game_date','posteam','defteam','isPass']).epa.agg(['sum','count']).reset_index()
def rolling(side, team_col):
    t = g.groupby(['game_id','game_date',team_col,'isPass'])[['sum','count']].sum().reset_index().rename(columns={team_col: 'team'})
    t = t.sort_values('game_date')
    out = []
    for (team, ip), z in t.groupby(['team','isPass']):
        z = z.copy()
        z['s10'] = z['sum'].shift(1).rolling(10, min_periods=1).sum()
        z['n10'] = z['count'].shift(1).rolling(10, min_periods=1).sum()
        out.append(z)
    t = pd.concat(out)
    lg = a.groupby('isPass').epa.mean().to_dict(); K = 120
    t['rate'] = (t.s10.fillna(0) + K * t.isPass.map(lg)) / (t.n10.fillna(0) + K)
    t = t.pivot_table(index=['game_id','team'], columns='isPass', values='rate').reset_index()
    t.columns = ['game_id', 'team', f'{side}_rush', f'{side}_pass']
    return t
off = rolling('off', 'posteam'); de = rolling('def', 'defteam')
a = a.merge(off, left_on=['game_id','posteam'], right_on=['game_id','team'], how='left').drop(columns='team')
a = a.merge(de, left_on=['game_id','defteam'], right_on=['game_id','team'], how='left').drop(columns='team')
a.to_parquet(OUT)
print(a.shape, a.season.value_counts().sort_index().to_dict())
print(a.call.value_counts().to_dict())
print(a[['off_pass','off_rush','def_pass','def_rush']].describe().round(3))
