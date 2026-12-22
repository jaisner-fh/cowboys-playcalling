"""Projected scores for every game in the league, tracked against the Vegas line.

Team ratings: pass and rush EPA per play for and against, plays per game and points, each adjusted for the
opponents faced and weighted to recent games (half-life 6 games). Plus the listed starting QB's EPA per dropback,
rest, neutral site, dome and wind. Two ridge regressions turn them into a margin and a total.
Every season is predicted by a model trained only on earlier seasons.

Picks for upcoming games go in scores_log.json. Once a game kicks off its entry is never changed again, and the
record grades that saved pick against the line saved with it. Games with no saved pick (Weeks 1-15 of 2026) are filled
in from information available before kickoff, and marked 'live': 0.

Backtest (Dec 2026, 2018-2026): about even with Vegas on winners, no edge against the spread or total.
Args: data_dir  site_data_dir  season"""
import sys, os, json, math, subprocess, datetime as dt, warnings; warnings.filterwarnings('ignore')
from zoneinfo import ZoneInfo
import pandas as pd, numpy as np
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
RAW, OUT, SEASON = sys.argv[1], sys.argv[2], int(sys.argv[3])
FIRST, TEST_FROM = 2012, 2018
BASE = 'https://github.com/nflverse/nflverse-data/releases/download'
FIX = {'OAK': 'LV', 'SD': 'LAC', 'STL': 'LA'}
now = dt.datetime.now(dt.timezone.utc)

def get(url, name, fresh):
    p = f'{RAW}/{name}'
    if fresh or not os.path.exists(p):
        subprocess.run(['curl', '-sfL', '--retry', '3', '-o', p + '.tmp', url], check=True); os.replace(p + '.tmp', p)
    return p
games = pd.read_csv(get('https://raw.githubusercontent.com/nflverse/nfldata/master/data/games.csv', 'games.csv', True), low_memory=False)
games = games[games.season.between(FIRST, SEASON)].replace({'home_team': FIX, 'away_team': FIX}).reset_index(drop=True)
teamwk = pd.concat([pd.read_parquet(get(f'{BASE}/stats_team/stats_team_week_{y}.parquet', f'teamwk{y}.parquet', y == SEASON)) for y in range(FIRST, SEASON + 1)])
players = pd.concat([pd.read_parquet(get(f'{BASE}/stats_player/stats_player_week_{y}.parquet', f'playerwk{y}.parquet', y == SEASON),
                     columns=['player_id', 'season', 'week', 'passing_epa', 'attempts', 'sacks_suffered']) for y in range(FIRST, SEASON + 1)])

# ---- one row per team per game, plus a dummy row per team after the season's last game that holds its rating today
t = teamwk.replace({'team': FIX, 'opponent_team': FIX})
db = t.attempts + t.sacks_suffered
t = pd.DataFrame({'season': t.season, 'week': t.week, 'team': t.team, 'opp': t.opponent_team, 'pe': t.passing_epa / db, 're': t.rushing_epa / t.carries, 'pl': db + t.carries})
side = lambda a, b: games[['game_id', 'season', 'week', f'{a}_team', f'{b}_team', f'{a}_score', f'{b}_score']].set_axis(['game_id', 'season', 'week', 'team', 'opp', 'pf', 'pa'], axis=1)
d = pd.concat([side('home', 'away'), side('away', 'home')])
teams = sorted(set(d[d.season == SEASON].team))
d = pd.concat([d, pd.DataFrame({'game_id': ['now_' + x for x in teams], 'season': SEASON, 'week': 99, 'team': teams})])
d = d.merge(t.drop(columns='opp'), on=['season', 'week', 'team'], how='left')
d = d.merge(t.drop(columns='team').rename(columns={'opp': 'team', 'pe': 'dpe', 're': 'dre', 'pl': 'dpl'}), on=['season', 'week', 'team'], how='left')
d = d.sort_values(['season', 'week', 'game_id', 'team']).reset_index(drop=True)
C = ['pe', 're', 'pl', 'dpe', 'dre', 'dpl', 'pf', 'pa']
FACES = dict(pe='dpe', re='dre', pl='dpl', dpe='pe', dre='re', dpl='pl', pf='pa', pa='pf')
form = lambda c: d.groupby('team')[c].transform(lambda s: s.shift().ewm(halflife=6, min_periods=4, ignore_na=True).mean())   # before the game only
raw = pd.DataFrame({'game_id': d.game_id, 'opp': d.team, **{'o_' + c: form(c) for c in C}})
d = d.merge(raw, on=['game_id', 'opp'], how='left')
for c in C:
    o = d['o_' + FACES[c]]; d['a_' + c] = d[c] - o + o.groupby([d.season, d.week]).transform('mean')
for c in C: d['f_' + c] = form('a_' + c)
F = d[['game_id', 'team'] + ['f_' + c for c in C]]

q = players[players.attempts > 0].copy(); q['n'] = q.attempts + q.sacks_suffered.fillna(0); q['k'] = q.season * 100 + q.week
qbs = {i: z.sort_values('k')[['k', 'passing_epa', 'n']].values for i, z in q.groupby('player_id')}
def qb_form(pid, k):                                    # last 20 games, pulled toward a below-average QB when the sample is small
    h = qbs.get(pid)
    if h is None: return -.08
    h = h[h[:, 0] < k][-20:]
    return (np.nansum(h[:, 1]) - .08 * 150) / (h[:, 2].sum() + 150)
x = games.copy()
last = {}                                               # a missing starter falls back to the team's last one
for i, r in x.sort_values(['season', 'week']).iterrows():
    for s in ('home', 'away'):
        if isinstance(r[s + '_qb_id'], str): last[r[s + '_team']] = (r[s + '_qb_id'], r[s + '_qb_name'])
        elif r[s + '_team'] in last: x.loc[i, [s + '_qb_id', s + '_qb_name']] = last[r[s + '_team']]
for p, s in (('h', 'home'), ('v', 'away')):
    x[p + '_qb'] = [qb_form(i, a * 100 + w) for i, a, w in zip(x[s + '_qb_id'], x.season, x.week)]
    x = x.merge(F.rename(columns={'team': s + '_team', **{'f_' + c: f'{p}_{c}' for c in C}}), on=['game_id', s + '_team'], how='left')
x['neutral'] = (x.location == 'Neutral').astype(int); x['rest'] = x.home_rest - x.away_rest
x['dome'] = x.roof.isin(['dome', 'closed']).astype(int); x['windy'] = x.wind.fillna(0) * (1 - x.dome)
X = [f'{p}_{c}' for p in 'hv' for c in C + ['qb']] + ['neutral', 'rest', 'dome', 'windy']
x = x.dropna(subset=X); played = x[x.result.notna()]

# ---- predict each season from earlier seasons only
fit = lambda tr, y: make_pipeline(StandardScaler(), RidgeCV(np.logspace(0, 4, 15))).fit(tr[X], tr[y])
P = []
for s in range(TEST_FROM, SEASON + 1):
    tr, te = played[played.season < s], x[x.season == s].copy()
    mm, mt = fit(tr, 'result'), fit(tr, 'total'); te['margin'], te['points'] = mm.predict(te[X]), mt.predict(te[X]); P.append(te)
P = pd.concat(P).reset_index(drop=True)
past = P[(P.season < SEASON) & P.result.notna()]; sigma = float((past.result - past.margin).std())
winp = lambda m: .5 * (1 + math.erf(m / sigma / math.sqrt(2)))

# ---- the saved picks
ET = ZoneInfo('America/New_York')
P['kick'] = [dt.datetime.fromisoformat(f"{a}T{b if isinstance(b, str) else '13:00'}").replace(tzinfo=ET) for a, b in zip(P.gameday, P.gametime)]
cur = P[P.season == SEASON].copy(); todo = cur[cur.result.isna()]
week = int((todo if len(todo) else cur).week.agg('min' if len(todo) else 'max'))
LOG = f'{OUT}/scores_log.json'; log = json.load(open(LOG)) if os.path.exists(LOG) else {}
num = lambda v, n=2: None if pd.isna(v) else round(float(v), n)
for r in cur[cur.week == week].itertuples():
    if pd.isna(r.result) and now < r.kick:
        log[r.game_id] = dict(margin=num(r.margin), points=num(r.points), line=num(r.spread_line), total_line=num(r.total_line), home_qb=r.home_qb_name, away_qb=r.away_qb_name, saved=now.isoformat(timespec='minutes'))
json.dump(log, open(LOG, 'w'), indent=1, sort_keys=True)
rows = []
for r in cur[cur.week <= week].sort_values(['week', 'kick', 'game_id']).itertuples():
    e = log.get(r.game_id) or dict(margin=num(r.margin), points=num(r.points), line=num(r.spread_line), total_line=num(r.total_line), home_qb=r.home_qb_name, away_qb=r.away_qb_name)
    rows.append(dict(id=r.game_id, week=int(r.week), type=r.game_type, day=r.gameday, kick=r.kick.isoformat(), home=r.home_team, away=r.away_team, neutral=int(r.neutral), live=int(r.game_id in log),
        **{k: e[k] for k in ('margin', 'points', 'line', 'total_line', 'home_qb', 'away_qb')}, home_wp=round(winp(e['margin']), 3),
        home_score=num(r.home_score, 0), away_score=num(r.away_score, 0)))

# ---- records
def rec(z):
    z = z[z.act.notna()]; dec = z[z.act != 0]; v = dec[dec.line.notna() & (dec.line != 0)]; a = z[z.line.notna()]; s = a[(a.act != a.line) & (a.margin != a.line)]; o = z[z.total_line.notna()]; u = o[(o.tot != o.total_line) & (o.points != o.total_line)]
    m = lambda b: None if not len(b) else round(float(b.mean()), 4)
    return dict(games=len(z), win=m((dec.margin > 0) == (dec.act > 0)), vegas_win=m((v.line > 0) == (v.act > 0)), miss=m((z.margin - z.act).abs()), vegas_miss=m((a.line - a.act).abs()),
        total_miss=m((z.points - z.tot).abs()), vegas_total_miss=m((o.total_line - o.tot).abs()), ats_n=len(s), ats=m((s.margin > s.line) == (s.act > s.line)), ou_n=len(u), ou=m((u.points > u.total_line) == (u.tot > u.total_line)))
G = pd.DataFrame(rows); G['act'] = G.home_score - G.away_score; G['tot'] = G.home_score + G.away_score
H = past.rename(columns={'spread_line': 'line'}).assign(act=past.result, tot=past.total)
K = ['margin', 'points', 'line', 'total_line', 'act', 'tot']
G[K] = G[K].astype(float)
hist = [dict(season=int(s), **rec(z)) for s, z in H.groupby('season')] + [dict(season=SEASON, **rec(G))]
overall = rec(pd.concat([H[K], G[K]]))

# ---- team ratings today: points better than an average team on a neutral field, split into offense and defense
f = F[F.game_id.str.startswith('now_')].set_index('team')[['f_' + c for c in C]].set_axis(C, axis=1)
f['qb'] = [qb_form(last[t][0], 999999) for t in f.index]; avg = f.mean()
lo = dict(neutral=1, rest=0, dome=0, windy=0)
def pts(h, v):                                          # points for each side
    row = pd.DataFrame([{**{'h_' + c: h[c] for c in f}, **{'v_' + c: v[c] for c in f}, **lo}])[X]
    m, n = mm.predict(row)[0], mt.predict(row)[0]; return (n + m) / 2, (n - m) / 2
b1, b2 = pts(avg, avg); b = (b1 + b2) / 2; rate = []
for tm, r in f.iterrows():
    a1, a2 = pts(r, avg); c1, c2 = pts(avg, r)
    off, de = (a1 + c2) / 2 - b, b - (a2 + c1) / 2
    z = G[G.act.notna() & ((G.home == tm) | (G.away == tm)) & (G.type == 'REG')]; w = np.where(z.home == tm, z.act, -z.act)
    rate.append(dict(team=tm, off=round(off, 2), deff=round(de, 2), net=round(off + de, 2), w=int((w > 0).sum()), l=int((w < 0).sum()), t=int((w == 0).sum()), qb=last[tm][1]))
rate = pd.DataFrame(rate)
for c in ('off', 'deff', 'net'): rate[c + '_rank'] = rate[c].rank(ascending=False, method='min').astype(int)

def dump(n, o): json.dump(o, open(f'{OUT}/{n}.json', 'w'), separators=(',', ':'), allow_nan=False)
dump('scores_games', rows); dump('scores_history', hist); dump('scores_ratings', rate.sort_values('net', ascending=False).to_dict('records'))
live = G[(G.live == 1)]
dump('scores_meta', dict(built=now.isoformat(timespec='minutes'), season=SEASON, week=week, sigma=round(sigma, 2), overall=overall, live=rec(live), first_live_week=int(live.week.min()) if len(live) else None))
print('scores: week', week, '| all seasons', overall, '|', SEASON, hist[-1])
