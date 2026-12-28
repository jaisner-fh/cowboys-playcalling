"""Who calls plays for every team, and how each caller's games have graded.
  callers.py list <data_dir>                         -> data_dir/callers.csv, one row per team-game
  callers.py page <data_dir> <scored.parquet> <site_data_dir>   -> callers.json for the page, plus each team's offensive callers

The list comes from Sam Hoppen's public file (github.com/samhoppen/NFL_public), which is updated during the season.
FIXES below win over it. If the download fails, the copy saved in pipeline/callers_backup.csv is used.
Checked against news reports on Dec 22, 2026."""
import sys, os, json, subprocess, pandas as pd, numpy as np
URL = 'https://raw.githubusercontent.com/samhoppen/NFL_public/main/data/all_playcallers.csv'
HERE = os.path.dirname(os.path.abspath(__file__)); MODE, RAW = sys.argv[1:3]
# (season, team, 'off' or 'def', first week, last week, caller). Add a line here when the public file is wrong or late.
FIXES = [
    (2026, 'WAS', 'def', 1, 18, 'Daronte Jones'),      # the file still has Dan Quinn, who called it late in 2025; Jones took over the calls when he was hired
]
MIN_GAMES = 4                                          # fewer than this and a caller is shown but not ranked
if MODE == 'list':
    try:
        subprocess.run(['curl', '-sfL', '--retry', '3', '-m', '60', '-o', f'{RAW}/playcallers_raw.csv', URL], check=True)
        p = pd.read_csv(f'{RAW}/playcallers_raw.csv'); p = p[p.season >= 2018]; assert len(p) > 1000 and p.team.nunique() == 32
        src = 'public file'
    except Exception as e:
        p = pd.read_csv(f'{HERE}/callers_backup.csv'); src = f'backup copy ({type(e).__name__})'
    p = p[['season', 'week', 'team', 'off_play_caller', 'def_play_caller']].copy()
    for s, t, side, a, b, who in FIXES: p.loc[(p.season == s) & (p.team == t) & p.week.between(a, b), f'{side}_play_caller'] = who
    p.to_csv(f'{RAW}/callers.csv', index=False); print('play-callers from', src, len(p), 'team-games'); sys.exit()

SCORED, OUT = sys.argv[3:5]
p = pd.read_csv(f'{RAW}/callers.csv'); s = pd.read_parquet(SCORED); season = int(s.season.max())
s['call_value'] -= s.call_value.mean(); s['execution'] = s.epa - s.x_chosen
s = s.merge(p.rename(columns={'team': 'posteam', 'off_play_caller': 'caller'})[['season', 'week', 'posteam', 'caller']], on=['season', 'week', 'posteam'], how='left')
rng = np.random.default_rng(0)
def boot(z, col):                                      # resample whole games
    g = z.groupby('game_id')[col].agg(['sum', 'count']).values; i = rng.integers(0, len(g), (4000, len(g)))
    return g[i, 0].sum(1) / g[i, 1].sum(1)
off, changes = [], []
for t, zt in s.groupby('posteam'):
    b = {}
    for c, z in zt.groupby('caller'):
        b[c] = boot(z, 'call_value')
        off.append(dict(caller=c, team=t, first=int(z.week.min()), last=int(z.week.max()), games=z.game_id.nunique(), plays=len(z), grade=z.call_value.mean(),
                        lo=np.percentile(b[c], 5), hi=np.percentile(b[c], 95), epa=z.epa.mean(), execution=z.execution.mean()))
    mine = sorted([r for r in off if r['team'] == t], key=lambda r: r['first'])
    if len(mine) == 2:
        x, y = mine; d = b[y['caller']] - b[x['caller']]
        changes.append(dict(side='Offense', team=t, old=x['caller'], new=y['caller'], week=y['first'], old_games=x['games'], new_games=y['games'], before=x['grade'], after=y['grade'], diff=y['grade'] - x['grade'], lo=np.percentile(d, 5), hi=np.percentile(d, 95)))
    f = f'{OUT}/teams/{t}.json'; j = json.load(open(f)); j['off_callers'] = [{k: r[k] for k in ('caller', 'first', 'last', 'games')} for r in mine]
    json.dump(j, open(f, 'w'), separators=(',', ':'))
dfn = []
for t in sorted(s.posteam.unique()):                   # defense.py already graded these
    j = json.load(open(f'{OUT}/teams/{t}.json')); m = [r for r in j['def_callers'] if r['season'] == season]
    for r in m: dfn.append(dict(caller=r['caller'], team=t, first=r['first_week'], last=r['last_week'], games=r['games'], plays=r['plays'], grade=r['vs_exp'], lo=r['lo'], hi=r['hi'], epa=r['epa'], pass_vs=r['pass_vs'], run_vs=r['run_vs']))
    c = j['def_meta']['change']
    if c:
        x, y = (next(r for r in m if r['caller'] == c[k]) for k in ('old', 'new'))
        changes.append(dict(side='Defense', team=t, old=c['old'], new=c['new'], week=y['first_week'], old_games=x['games'], new_games=y['games'], before=x['vs_exp'], after=y['vs_exp'], diff=c['diff'], lo=c['lo'], hi=c['hi']))
def rank(rows, low_is_good):
    q = sorted([r for r in rows if r['games'] >= MIN_GAMES], key=lambda r: r['grade'] if low_is_good else -r['grade'])
    for i, r in enumerate(q): r['rank'] = i + 1
    for r in rows:
        r.setdefault('rank', None); good, bad = (r['hi'] < 0, r['lo'] > 0) if low_is_good else (r['lo'] > 0, r['hi'] < 0)
        r['read'] = None if r['rank'] is None else 'better' if good else 'worse' if bad else 'even'
    return q + sorted([r for r in rows if r['rank'] is None], key=lambda r: -r['games'])
rnd = lambda rows: [{k: round(float(v), 4) if isinstance(v, (float, np.floating)) else v for k, v in r.items()} for r in rows]
out = dict(season=season, week=int(s.week.max()), min_games=MIN_GAMES, offense=rnd(rank(off, False)), defense=rnd(rank(dfn, True)), changes=rnd(sorted(changes, key=lambda c: (c['side'] != 'Offense', c['week']))))
json.dump(out, open(f'{OUT}/callers.json', 'w'), separators=(',', ':'))
miss = int(s.caller.isna().sum())
print('callers:', len(off), 'offense', len(dfn), 'defense', len(changes), 'changes | snaps with no caller', miss)
