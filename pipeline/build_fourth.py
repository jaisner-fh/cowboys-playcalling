"""Build every 3rd/4th & <=2 snap 2018-2026 with call type, box count and personnel."""
import sys, re, pandas as pd, numpy as np
D = sys.argv[1]; OUT = sys.argv[2]
cols = ['game_id','play_id','season','season_type','week','posteam','defteam','home_team','down','ydstogo','yardline_100',
        'goal_to_go','qtr','game_seconds_remaining','half_seconds_remaining','score_differential','wp','wpa','vegas_wp',
        'posteam_timeouts_remaining','defteam_timeouts_remaining','play_type','pass','rush','qb_scramble','sack',
        'rusher_player_id','passer_player_id','rusher_player_name','passer_player_name','first_down','touchdown','td_team',
        'yards_gained','shotgun','no_huddle','two_point_attempt','penalty','desc','epa','roof','qb_dropback','time']
fr = []
for y in range(2018, 2027):
    p = pd.read_parquet(f'{D}/pbp{y}.parquet', columns=cols)
    p = p[p.season_type == 'REG']
    # QBs = anyone who threw a pass for that team in that game
    qbs = p.loc[p.passer_player_id.notna(), ['game_id','posteam','passer_player_id']].drop_duplicates()
    qbs = set(zip(qbs.game_id, qbs.posteam, qbs.passer_player_id))
    s = p[p.down.isin([3, 4]) & (p.ydstogo <= 2) & p.play_type.isin(['run','pass']) & (p.two_point_attempt != 1)].copy()
    s['qb_run'] = [((g, t, r) in qbs) and sc == 0 and ru == 1 for g, t, r, sc, ru in zip(s.game_id, s.posteam, s.rusher_player_id, s.qb_scramble, s.rush)]
    s['call'] = np.where(s['pass'] == 1, 'pass', np.where(s.qb_run, 'qb_run', 'run'))
    if y <= 2025:
        pt = pd.read_parquet(f'{D}/part{y}.parquet', columns=['nflverse_game_id','play_id','defenders_in_box','offense_personnel','offense_formation'])
        pt = pt.rename(columns={'nflverse_game_id': 'game_id'})
        s = s.merge(pt, on=['game_id','play_id'], how='left')
    else:
        s['defenders_in_box'] = np.nan; s['offense_personnel'] = None; s['offense_formation'] = None
    if y >= 2022:
        f = pd.read_parquet(f'{D}/ftn{y}.parquet', columns=['nflverse_game_id','nflverse_play_id','n_defense_box','is_qb_sneak','qb_location','is_motion','n_offense_backfield'])
        f = f.rename(columns={'nflverse_game_id': 'game_id', 'nflverse_play_id': 'play_id'}); f['play_id'] = f.play_id.astype(float)
        s['play_id'] = s.play_id.astype(float)
        s = s.merge(f, on=['game_id','play_id'], how='left')
    fr.append(s)
a = pd.concat(fr, ignore_index=True)
a['box'] = a.defenders_in_box.fillna(a.get('n_defense_box'))
def cnt(x, pos):
    if not isinstance(x, str): return np.nan
    m = re.search(r'(\d+) ' + pos + r'(,|$)', x); return int(m.group(1)) if m else 0
a['n_wr'] = a.offense_personnel.map(lambda x: cnt(x, 'WR'))
a['n_te'] = a.offense_personnel.map(lambda x: cnt(x, 'TE'))
a['n_ol'] = a.offense_personnel.map(lambda x: sum(cnt(x, k) for k in ('C','G','T')) if isinstance(x, str) else np.nan)
a['conv'] = ((a.first_down == 1) | ((a.touchdown == 1) & (a.td_team == a.posteam))).astype(int)
a['wp_post'] = (a.wp + a.wpa).clip(0, 1)
a.to_parquet(OUT)
print(a.shape); print(a.groupby(['season','call']).size().unstack())
print('box coverage by season', a.groupby('season').box.apply(lambda b: b.notna().mean()).round(2).to_dict())
print('personnel coverage', a.groupby('season').n_wr.apply(lambda b: b.notna().mean()).round(2).to_dict())
f = a[a.is_qb_sneak.notna()]
print('qb_run vs FTN sneak crosstab'); print(pd.crosstab(f.call, f.is_qb_sneak))
print('max 2026 week', a[a.season == 2026].week.max())
