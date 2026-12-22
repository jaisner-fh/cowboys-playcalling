"""Style profile for every offensive play-caller: the habits that follow a coach from team to team.
Tested on 2006-2026 (Dec 2026): these five carried over when a caller changed teams (correlation 0.34 to 0.56).
Results did not (offense EPA per play -0.12), so this says how a coach will play, not how well it will work.
Args: data_dir  site_data_dir  season"""
import sys, json, pandas as pd, numpy as np
RAW, OUT, SEASON = sys.argv[1], sys.argv[2], int(sys.argv[3])
FIRST, FULL, SOME, RECENT, GONE = 2018, 400, 150, 4, 3     # first season used; snaps for a full season; snaps to show at all; seasons averaged; how far back a former caller is listed
T = ['motion', 'play_action', 'shotgun', 'no_huddle', 'predictable']
cols = ['game_id', 'play_id', 'season', 'season_type', 'week', 'posteam', 'down', 'wp', 'half_seconds_remaining', 'xpass', 'qb_dropback', 'play_type', 'qb_kneel', 'qb_spike', 'two_point_attempt', 'shotgun', 'no_huddle', 'drive']
p = pd.concat([pd.read_parquet(f'{RAW}/pbp{y}.parquet', columns=cols).query("season_type == 'REG'") for y in range(FIRST, SEASON + 1)], ignore_index=True)
p = p[p.play_type.isin(['run', 'pass']) & (p.qb_kneel != 1) & (p.qb_spike != 1) & (p.two_point_attempt != 1) & p.down.notna()].sort_values(['game_id', 'play_id'])
c = pd.read_csv(f'{RAW}/callers.csv').rename(columns={'team': 'posteam', 'off_play_caller': 'caller'})[['season', 'week', 'posteam', 'caller']]
p = p.merge(c, on=['season', 'week', 'posteam'], how='left')
p['isPass'] = (p.qb_dropback == 1).astype(float); p['over'] = 100 * (p.isPass - p.xpass); p['prev'] = p.groupby(['game_id', 'drive', 'posteam']).isPass.shift()
f = pd.concat([pd.read_parquet(f'{RAW}/ftn{y}.parquet', columns=['nflverse_game_id', 'nflverse_play_id', 'is_motion', 'is_play_action']) for y in range(2022, SEASON + 1)])
f = f.rename(columns={'nflverse_game_id': 'game_id', 'nflverse_play_id': 'play_id'}).drop_duplicates(['game_id', 'play_id'])
f['play_id'] = f.play_id.astype(float); p['play_id'] = p.play_id.astype(float); p = p.merge(f, on=['game_id', 'play_id'], how='left')
n = p[p.wp.between(.2, .8) & (p.half_seconds_remaining > 120)]           # neutral situations
K = ['season', 'posteam', 'caller']; s = p.groupby(K).size().rename('snaps').to_frame()
s['games'] = p.groupby(K).game_id.nunique()
s['motion'] = 100 * p[p.is_motion.notna()].assign(v=lambda d: d.is_motion.astype(float)).groupby(K).v.mean()
s['play_action'] = 100 * p[p.is_play_action.notna() & (p.isPass == 1) & (p.down <= 2)].assign(v=lambda d: d.is_play_action.astype(float)).groupby(K).v.mean()
s['shotgun'] = 100 * n.groupby(K).shotgun.mean(); s['no_huddle'] = 100 * n.groupby(K).no_huddle.mean()
s['predictable'] = n[n.prev == 0].groupby(K).over.mean() - n[n.prev == 1].groupby(K).over.mean()     # points more likely to switch between run and pass than the spot calls for
s = s.reset_index()
for t in T:                                              # percentile among full-season callers that year; small samples are placed on the same scale
    def pct(z):
        ref = z[(z.snaps >= FULL) & z[t].notna()][t].values
        return z[t].map(lambda v: np.nan if pd.isna(v) or not len(ref) else 100 * ((ref < v).sum() + .5 * (ref == v).sum()) / len(ref))
    s[t + '_pct'] = s.groupby('season', group_keys=False)[[t, 'snaps']].apply(pct)
rows = []
for who, z in s.groupby('caller'):
    z = z.sort_values('season'); now = z[z.season == SEASON]; full = z[z.snaps >= FULL].tail(RECENT); last = z.iloc[-1]
    if now.empty and (full.empty or full.season.max() < SEASON - GONE): continue
    r = dict(caller=who, team=last.posteam, active=int(len(now) > 0), last=int(last.season), snaps=int(now.snaps.sum()), games=int(now.games.sum()), seasons=len(full), span=[int(full.season.min()), int(full.season.max())] if len(full) else None)
    ok = len(now) and now.snaps.iloc[-1] >= SOME; q = now.iloc[-1] if ok else None
    g = lambda v, d=0: None if v is None or pd.isna(v) else round(float(v), d)
    r['now'] = {t: g(q[t + '_pct']) for t in T} if ok else None; r['rate'] = {t: g(q[t], 1) for t in T} if ok else None
    r['small'] = int(bool(ok) and q.snaps < FULL)
    r['recent'] = {t: g(full[t + '_pct'].mean()) for t in T} if len(full) else None
    rows.append(r)
def near(r, key):                                        # closest style: smallest average gap over the five habits
    a = r[key]
    if not a or any(v is None for v in a.values()): return None
    best = min(((np.mean([abs(a[t] - o[key][t]) for t in T]), o['caller']) for o in rows if o is not r and o[key] and not any(v is None for v in o[key].values())), default=None)
    return dict(caller=best[1], gap=round(float(best[0]), 1)) if best else None
for r in rows: r['near_now'], r['near_recent'] = near(r, 'now'), near(r, 'recent')
rows.sort(key=lambda r: (-r['active'], r['caller'].split()[-1]))
json.dump(dict(season=SEASON, week=int(p[p.season == SEASON].week.max()), charted_week=int(p[(p.season == SEASON) & p.is_motion.notna()].week.max()), full=FULL, some=SOME, rows=rows), open(f'{OUT}/styles.json', 'w'), separators=(',', ':'), allow_nan=False)
print('styles:', len(rows), 'callers,', sum(r['active'] for r in rows), 'active')
